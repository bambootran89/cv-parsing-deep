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
                token_text = b['text'].split(" ")
                if end + len(token_text) + 1 > seq_len_max:
                    end = 0
                    if len(labels) > 0:
                        samples.append({"text": sam, "entities": labels})
                    sam = ""
                    labels = []
                sam += text + " $ "
                if len(b['labels']) > 0:
                    for l in b['labels']:
                        if l[-1] in ner_limit:
                            s, e, _ = l
                            ns, ne = iob_charactor_to_word(text, s, e)
                            entity = {"slot": l[-1], "start": ns + end+1, "exclusive_end": ne + end+1}
                            labels.append(entity)
                end += len(token_text) + 1

            if len(sam) > seq_len_max:
                continue
            if len(labels) > 0:
                samples.append({"text": sam, "entities": labels})
            if len(sam) > max_len:
                max_len = len(sam)

        return samples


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
    end = 0
    samples = []
    for text in block:
        token_text = text.split(" ")
        if end + len(token_text) + 1 > seq_len_max:
            samples.append({"text": sam, "entities": []})
            sam = ""
            end = 0
        sam += text + " $ "
        end += len(token_text) + 1

    samples.append({"text": sam, "entities": []})

    return samples


if __name__ == '__main__':
    """
    it is main function
    """

    r = read_raw_data('../../../ner_data/info_ner.txt',
                      seq_len_max=15,
                      ner_limit={'name', 'email', 'phone', 'dob','sex','address','title'})
    print(r)
    print(len(r))