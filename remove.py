import glob
import os
import filecmp
import re

if __name__ == '__main__':

    done = set([f.split("/")[-1] for f in glob.glob("labeled/*/*/*pdf")])

    f_check_list = glob.glob("new_cvs/*/*pdf") + glob.glob("test_sample/*pdf") + glob.glob("cvs_need_check/*pdf")

    for f in f_check_list:
        if f.split("/")[-1] in done:
            print("I will remove ", f)
            os.remove(f)

    done = glob.glob("labeled/*/*/*pdf") + f_check_list

    for i in range(len(done)):
        for j in range(i+1, len(done),1):
            try:
                if filecmp.cmp(done[i], done[j]):
                    if "train" in done[i] and "train" not in done[j]:
                        os.remove(done[j])
                    elif "train" in done[j] and "train" not in done[i]:
                        os.remove(done[i])
                    elif "test" in done[j] and "test" not in done[i]:
                        os.remove(done[i])
                    elif "test" in done[i] and "test" not in done[j]:
                        os.remove(done[j])
                    else:
                        os.remove(done[i])

                    print(done[i], done[j])
            except:
                pass

    f_check_list = glob.glob("new_cvs/*/*pdf") + glob.glob("test_sample/*pdf") + glob.glob("cvs_need_check/*pdf")
    done = glob.glob("labeled/*/*/*pdf") + f_check_list

    keep_set = set([re.sub(".pdf", "", i.split("/")[-1]) for i in done])

    f_check_list = glob.glob("new_cvs/*/*") + glob.glob("test_sample/*") + glob.glob("cvs_need_check/*")

    done = glob.glob("labeled/*/*/*") + f_check_list

    check_dict = dict([(re.sub(".json|page.+", "", i.split("/")[-1]), i) for i in done if '.pdf' not in i])
    for f in done:
        if '.pdf' not in f and re.sub(".json|page.+", "", f.split("/")[-1]) not in keep_set:
            try:
                os.remove(f)
            except:
                print(f)

    f_check_list = glob.glob("new_cvs/*/*xml")
    done = glob.glob("labeled/*/*/*xml") + f_check_list

    keep_set = set([re.sub("page.+", "", i.split("/")[-1]) for i in done])

    f_check_list = glob.glob("new_cvs/*/*")
    done = glob.glob("labeled/*/*/*") + f_check_list
    for f in done:
        check = re.sub(".pdf|.json|page.+", "", f.split("/")[-1])
        if check not in keep_set:
            try:
                print(check, f)
                os.remove(f)
            except:
                print(f)
