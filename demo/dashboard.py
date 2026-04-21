import streamlit as st
import pandas as pd
import time
from collections import deque

from env.workload_gen import WorkloadGenerator
from env.cpu_env import CPUSchedulerEnv
from models.ppo_agent import PPOAgent

# ----------------------------
# CONFIG
# ----------------------------
st.set_page_config(layout="wide")
st.title("Adaptive CPU Scheduler Monitor")

# ----------------------------
# SIDEBAR
# ----------------------------
num_proc = st.sidebar.slider("Processes", 3, 12, 6)
speed = st.sidebar.slider("Speed", 0.2, 2.0, 0.8)
seed = st.sidebar.number_input("Seed", value=42)

auto_run = st.sidebar.toggle("Auto-run", True)
step_btn = st.sidebar.button("Step")
reset_btn = st.sidebar.button("Reset")

# ----------------------------
# INIT
# ----------------------------
def init():
    gen = WorkloadGenerator(seed=int(seed))
    processes = gen.generate(n=num_proc)

    env = CPUSchedulerEnv(processes)
    agent = PPOAgent(env)
    agent.load()

    state, _ = env.reset()

    return env, agent, state


if "env" not in st.session_state or reset_btn:
    env, agent, state = init()

    st.session_state.env = env
    st.session_state.agent = agent
    st.session_state.state = state

    # 🔥 CRITICAL RESETS
    st.session_state.history = deque(maxlen=80)
    st.session_state.logs = deque(maxlen=8)
    st.session_state.done = False

env = st.session_state.env
agent = st.session_state.agent
state = st.session_state.state
done = st.session_state.done

# ----------------------------
# STEP FUNCTION
# ----------------------------
def step():
    if st.session_state.done:
        return None

    p = env.current_process

    if p is None:
        st.session_state.done = True
        return None

    action = agent.model.predict(state)[0]
    new_state, reward, done_flag, _, _ = env.step(action)

    pred, conf = env.predictor.predict(p)

    # update history
    st.session_state.history.append({
        "queue": p.queue_level,
        "remaining": p.remaining,
        "conf": conf
    })

    st.session_state.logs.appendleft(
        f"P{p.pid} → {['Promote','Stay','Demote'][action]}"
    )

    st.session_state.state = new_state

    if done_flag:
        st.session_state.done = True

    return (p, action, pred, conf)


# ----------------------------
# EXECUTION CONTROL
# ----------------------------
info = None

if not done:
    if auto_run:
        info = step()
        time.sleep(speed)
        st.rerun()

    elif step_btn:
        info = step()

# ----------------------------
# UI
# ----------------------------
left, right = st.columns([1.2, 1.8])

with left:
    st.subheader("Current Process")

    if done:
        st.success("All processes completed")
    else:
        p, action, pred, conf = info

        c1, c2, c3 = st.columns(3)
        c1.metric("PID", p.pid)
        c2.metric("Queue", p.queue_level)
        c3.metric("Remaining", p.remaining)

        st.metric("Action", ["Promote", "Stay", "Demote"][action])

    st.divider()

    st.subheader("Queues")

    for i, q in enumerate(env.queues):
        items = [f"P{proc.pid}" for _, _, proc in q]
        st.write(f"Q{i}: {items}")

    st.divider()

    st.subheader("Event Feed")
    for log in st.session_state.logs:
        st.write(log)

with right:
    st.subheader("Metrics")

    hist = pd.DataFrame(list(st.session_state.history))

    if not hist.empty:
        c1, c2 = st.columns(2)

        with c1:
            st.line_chart(hist["queue"])

        with c2:
            st.line_chart(hist["remaining"])

        c3, c4 = st.columns(2)

        with c3:
            st.line_chart(hist["conf"])

        with c4:
            df = pd.DataFrame({
                "Process": [p.pid for p in env.processes],
                "Remaining": [p.remaining for p in env.processes]
            })
            st.bar_chart(df.set_index("Process"))