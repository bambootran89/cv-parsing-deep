import json
import re


def read_raw_data(txt_file, seq_len_max=60, ner_limit={}):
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
                    if len(b['labels']) > 0:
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
                text = re.sub("–|;|\(|\)|/|-|,|:"," ",text)
                if len(sam.split(" ")) + len(text.split(" "))> seq_len_max-2:
                    end = 0
                    if len(labels) > 0:
                        samples.append({"text": " ".join(sam.split(" ")[:seq_len_max-2]), "entities": labels})
                        tagger_label_checker(labels, seq=['SOS'] + sam.split(" ")[:seq_len_max-2] + ["EOS"])
                    sam = ""
                    labels = []
                sam += text + " "

                if len(b['labels']) > 0:
                    for l in b['labels']:
                        if l[-1] in ner_limit:
                            s, e, _ = l
                            ns, ne = iob_charactor_to_word(text, s, e)
                            if min(ns + end+1, seq_len_max-1) == min(ne + end+1, seq_len_max-1):
                                print("GGGG", min(ns + end+1, seq_len_max-1), text[s:e],"++++" ,sam, s, e , end)
                            else:
                                entity = {"slot": l[-1], "start": min(ns + end+1, seq_len_max-1), "exclusive_end": min(ne + end+1, seq_len_max-1) }
                                #toks = ['SOS']  + sam.split(" ") + ["EOS"]
                                #print(l[-1], toks[ns + end+1:ne + end+1], text[s:e])
                                labels.append(entity)

                end = len(sam.split(" "))-1

            if len(sam.split(" "))> seq_len_max-2:
                print("HHHHHHHH", sam)
                continue
            if len(labels) > 0:
                samples.append({"text": " ".join(sam.split(" ")[:seq_len_max-2]), "entities": labels})
                tagger_label_checker(labels, seq=['SOS'] + sam.split(" ") + ["EOS"])

            if len(sam) > max_len:
                max_len = len(sam)

        return samples


def tagger_label_checker(input_slots, seq=[], is_debug=False):  # done
    """
    :param params:
    :param input_slots: input_slots
    :return: return iob tagger
    """
    if is_debug:
        for slot in input_slots:
            if seq[slot['start']:slot['exclusive_end']]==['']:
                print("need debuging: ", seq, input_slots)
            print(slot['slot'], seq[slot['start']:slot['exclusive_end']])


def iob_charactor_to_word(text, start, end):
    index_of_word = []
    s = 0
    for w in list(text):
        if w!=" ":
            index_of_word.append(s)
        else:
            s+=1
            index_of_word.append(s)
    s += 1
    index_of_word.append(s)
    if end < len(text) and text[end]!=" ":
        return index_of_word[start], index_of_word[end]+1
    else:
        return index_of_word[start], index_of_word[end]


def parsing_to_predict(block, seq_len_max=60):
    sam = ""
    loc_sam = []
    samples = []
    loc_samples = []
    for i in range(len(block)):
        text = block[i]
        text = re.sub("–|;|\(|\)|/|-|,|:", " ", text)
        loc = [i]*len(text.split(" "))
        if len(sam.split(" ")) + len(text.split(" "))> seq_len_max-2:
            join_text = " ".join(sam.split(" ")[:seq_len_max-2])
            samples.append({"text": join_text, "entities": []})
            loc_samples.append(loc_sam[:len(join_text.split(" "))])
            sam = ""
            loc_sam=[]
        sam += text + " "
        loc_sam+=loc+[-1]

    join_text = " ".join(sam.split(" ")[:seq_len_max-2])
    samples.append({"text": join_text, "entities": []})
    loc_samples.append(loc_sam[:len(join_text.split(" "))])

    return samples, loc_samples


if __name__ == '__main__':
    """
    it is main function
    """

    r = read_raw_data('../../../ner_data/info_ner.txt',
                      seq_len_max=20,
                      ner_limit={'name', 'email', 'phone', 'dob', 'address', 'sex', 'title'})
    print(r)
    print(len(r))