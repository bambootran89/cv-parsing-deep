import json
import re


def read_raw_data(txt_file, seq_len_max=60):
    with open(txt_file) as fp:
        blocks = []
        block = []
        dict_line = {}
        while True:
            line = fp.readline()
            if not line:
                break
            dict_line = json.loads(line)
            if re.search('VIMENTOR.COM', dict_line['text']):
                check = False
                for b in block:
                    if len(b['labels']) >0:
                        check = True
                        break
                if check:
                    blocks.append(block)

                block = []
            else:
                block.append(dict_line)

        if dict_line['text'] != 'VIMENTOR.COM' and len(block) > 0:
            blocks.append(block)

        samples = []
        max_len = 0
        for block in blocks:
            sam = ""
            labels = []
            end = 0
            for b in block:
                text = b['text']
                if end + len(text) + 1 > seq_len_max:
                    end = 0
                    if len(labels) > 0:
                        samples.append({"text": sam, "entities": labels})
                    sam = ""
                    labels = []
                sam += text + "$"
                if len(b['labels']) >0:
                    for l in b['labels']:
                        if l[-1] in {'name','email','phone','dob','sex','address','title'}:
                            entity = {"slot":  l[-1], "start": l[0]+end, "exclusive_end":l[1]+end}
                            labels.append(entity)
                end += len(text) + 1
            if len(sam)>seq_len_max:
                continue
            if len(labels)>0:
                samples.append({"text": sam, "entities": labels})
            if len(sam)>max_len:
                max_len = len(sam)

        return samples


if __name__ == '__main__':
    """
    it is main function
    """

    r = read_raw_data('../../../ner_data/info_ner.txt')
    print(r, len(r))