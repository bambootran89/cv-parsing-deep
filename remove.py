import glob
import os

if __name__ == '__main__':
    done = set([f.split("/")[-1] for f in glob.glob("labeled/*/*/*")])
    for f in glob.glob("test_sample/*"):
        if f.split("/")[-1] in done:
            print("I will remove ", f)
            os.remove(f)

