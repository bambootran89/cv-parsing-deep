import glob
import os
import filecmp
import re

if __name__ == '__main__':

    done = set([f.split("/")[-1] for f in glob.glob("labeled/*/*/*pdf") + glob.glob("new_cvs/*/*/*pdf")])

    f_check_list = glob.glob("cvs_need_check/*/*/*pdf")

    for f in f_check_list:
        if f.split("/")[-1] in done:
            print("I will remove ", f)
            os.remove(f)

    done = glob.glob("labeled/*/*/*pdf") + f_check_list

    for i in range(len(done)):
        for j in range(i+1, len(done),1):
            try:
                if filecmp.cmp(done[i], done[j]):
                    if "cvs_need_check" in done[j]:
                        os.remove(done[j])
                    print(done[i], done[j])
            except:
                pass

    done = glob.glob("labeled/*/*/*pdf") + glob.glob("new_cvs/*/*/*pdf") + glob.glob("cvs_need_check/*/*/*pdf")

    keep_set = set([re.sub(".pdf", "", i.split("/")[-1]) for i in done])

    done = glob.glob("labeled/*/*/*pdf") + glob.glob("new_cvs/*/*/*pdf") + glob.glob("cvs_need_check/*/*/*pdf")

    check_dict = dict([(re.sub(".json|page.+", "", i.split("/")[-1]), i) for i in done if '.pdf' not in i])
    for f in done:
        if '.pdf' not in f and re.sub(".json|page.+", "", f.split("/")[-1]) not in keep_set:
            try:
                os.remove(f)
            except:
                print(f)

    done = glob.glob("labeled/*/*/*xml") + glob.glob("new_cvs/*/*/*xml") + glob.glob("cvs_need_check/*/*/*xml")

    keep_set = set([re.sub("page.+", "", i.split("/")[-1]) for i in done])

    done = glob.glob("labeled/*/*/*") + glob.glob("new_cvs/*/*/*") + glob.glob("cvs_need_check/*/*/*")

    for f in done:
        check = re.sub(".pdf|.json|page.+", "", f.split("/")[-1])
        if check not in keep_set:
            try:
                print(check, f)
                os.remove(f)
            except:
                print(f)