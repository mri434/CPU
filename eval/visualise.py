import matplotlib.pyplot as plt

def plot_comparison(results):
    names = list(results.keys())

    turnaround = [results[n][0] for n in names]
    response = [results[n][1] for n in names]

    # Turnaround
    plt.figure()
    plt.bar(names, turnaround)
    plt.title("Average Turnaround Time")
    plt.ylabel("Time")
    plt.savefig("turnaround_comparison.png", dpi=150, bbox_inches='tight')
    plt.show()   # 👈 IMPORTANT

    # Response
    plt.figure()
    plt.bar(names, response)
    plt.title("Average Response Time")
    plt.ylabel("Time")
    plt.savefig("response_comparison.png", dpi=150, bbox_inches='tight')
    plt.show()   # 👈 IMPORTANT