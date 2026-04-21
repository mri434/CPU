from manim import *
import random

class SchedulerSimulation(Scene):
    def construct(self):

        # ----------------------------
        # CREATE QUEUES
        # ----------------------------
        queues = VGroup()
        queue_boxes = []

        for i in range(4):
            rect = Rectangle(width=6, height=0.8)
            rect.shift(UP * (2 - i*1.2))

            label = Text(f"Q{i}", font_size=24).next_to(rect, LEFT)

            queues.add(VGroup(rect, label))
            queue_boxes.append(rect)

        self.play(Create(queues))

        # ----------------------------
        # CREATE PROCESSES
        # ----------------------------
        processes = []

        for i in range(5):
            square = Square(side_length=0.4, color=BLUE)
            square.move_to(queue_boxes[0].get_left() + RIGHT*(i+1))

            processes.append({
                "obj": square,
                "queue": 0,
                "remaining": random.randint(5, 20)
            })

        self.play(*[FadeIn(p["obj"]) for p in processes])

        # ----------------------------
        # TITLE
        # ----------------------------
        title = Text("Adaptive CPU Scheduler Simulation", font_size=30)
        title.to_edge(UP)

        self.play(Write(title))

        # ----------------------------
        # SIMULATION LOOP
        # ----------------------------
        for step in range(15):

            p = random.choice(processes)

            # Fake ML prediction
            is_interactive = p["remaining"] < 10

            # Color change = ML insight
            if is_interactive:
                self.play(p["obj"].animate.set_color(GREEN), run_time=0.3)
            else:
                self.play(p["obj"].animate.set_color(RED), run_time=0.3)

            # Fake RL decision
            action = random.choice(["promote", "stay", "demote"])

            if action == "promote" and p["queue"] > 0:
                p["queue"] -= 1
            elif action == "demote" and p["queue"] < 3:
                p["queue"] += 1

            # Move process
            target_pos = queue_boxes[p["queue"]].get_left() + RIGHT*(random.randint(1,5))

            self.play(
                p["obj"].animate.move_to(target_pos),
                run_time=0.8
            )

            # Decrease work
            p["remaining"] -= 1

            # Show decision text
            text = Text(f"Action: {action}", font_size=20).to_edge(DOWN)

            self.play(FadeIn(text), run_time=0.3)
            self.wait(0.3)
            self.play(FadeOut(text))

        # ----------------------------
        # END
        # ----------------------------
        end_text = Text("Simulation Complete", font_size=28)
        end_text.to_edge(DOWN)

        self.play(Write(end_text))
        self.wait(2)