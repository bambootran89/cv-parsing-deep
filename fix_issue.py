import glob
import shutil
import re
if __name__ == '__main__':

    values = glob.glob("cvs_need_check/*xml")
    keys = [i.split("/")[-1] for i in values]
    k_v = dict(zip(keys, values))
    for f in glob.glob("cvs_need_check/*/*/*pdf"):

        for i in range(10):
            try:
                s = re.sub(".pdf", "page_%d.xml" % i, f)
                k = s.split("/")[-1]
                shutil.move(k_v[k], s)
            except:
                print(i)