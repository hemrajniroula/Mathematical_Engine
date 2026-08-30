import matplotlib.pyplot as plt

def plot_loss(loss_history, title="Training Loss"):
    plt.figure(figsize=(9, 5))
    plt.plot(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True)
    plt.show()
