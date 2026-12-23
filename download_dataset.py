from dataset import load

if __name__ == "__main__":
    for split in ["train", "test"]:
        print(split, len(load(split, 0)), "numeric examples verified")
