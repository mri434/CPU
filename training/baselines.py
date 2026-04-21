class FCFS:
    def run(self, processes):
        time = 0
        results = []

        for p in sorted(processes, key=lambda x: x.arrival):
            start = max(time, p.arrival)
            finish = start + p.burst

            turnaround = finish - p.arrival
            response = start - p.arrival

            results.append((turnaround, response))
            time = finish

        return results


class RoundRobin:
    def __init__(self, quantum=4):
        self.quantum = quantum

    def run(self, processes):
        queue = processes[:]
        time = 0

        remaining = {p.pid: p.burst for p in processes}
        arrival = {p.pid: p.arrival for p in processes}

        first_response = {}
        completed = []

        while queue:
            p = queue.pop(0)

            if time < arrival[p.pid]:
                time = arrival[p.pid]

            if p.pid not in first_response:
                first_response[p.pid] = time - arrival[p.pid]

            exec = min(self.quantum, remaining[p.pid])
            time += exec
            remaining[p.pid] -= exec

            if remaining[p.pid] > 0:
                queue.append(p)
            else:
                turnaround = time - arrival[p.pid]
                response = first_response[p.pid]
                completed.append((turnaround, response))

        return completed


class SJF:
    def run(self, processes):
        time = 0
        completed = []
        processes = sorted(processes, key=lambda x: x.arrival)

        ready = []

        while processes or ready:
            while processes and processes[0].arrival <= time:
                ready.append(processes.pop(0))

            if not ready:
                time += 1
                continue

            ready.sort(key=lambda x: x.burst)
            p = ready.pop(0)

            start = time
            finish = time + p.burst

            turnaround = finish - p.arrival
            response = start - p.arrival

            completed.append((turnaround, response))
            time = finish

        return completed