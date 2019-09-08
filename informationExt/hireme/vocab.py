__author__ = 'bamboo'
import re
import dateutil.parser as dparser


def is_name(name, vocabs):
    name = re.sub(r'[\(\):•]', '', name)
    name = name.strip()
    tockens = name.lower().split(" ")[:5]

    in_vocabs = []
    for n in tockens:
        in_vocabs.append(n in vocabs)
    return [1.0 * sum(in_vocabs) / len(in_vocabs), \
            len(tockens) in [3, 4, 5, 6], \
            sum([k[0].isupper() for k in name.split(" ") if len(k) > 0]) / len(name.split(" "))]


def is_email(value):
    pattern = "([a-zA-Z0-9_\-\.]+)@((\[[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.)|(([a-zA-Z0-9\-]+\.)+))([a-zA-Z]{2,4}|[0-9]{1,3})(\]?)"
    if re.search(pattern, value):
        return [1.0]
    else:
        return [0.0]


def is_contain_key(name, vocabs, request=None):
    name = name.lower()
    if request:
        for i in request:
            if i in name:
                return [1.0]
    name = name.strip()
    for v in vocabs:
        if re.search(v, name):
            return [1.0]
    return [0.0]


def generate_ngrams(s, n):
    # Convert to lowercases
    s = s.lower().strip()
    s1 = u'ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝàáâãèéêìíòóôõùúýĂăĐđĨĩŨũƠơƯưẠạẢảẤấẦầẨẩẪẫẬậẮắẰằẲẳẴẵẶặẸẹẺẻẼẽẾếỀềỂểỄễỆệỈỉỊịỌọỎỏỐốỒồỔổỖỗỘộỚớỜờỞởỠỡỢợỤụỦủỨứỪừỬửỮữỰựỲỳỴỵỶỷỸỹ '

    def check_vietnameese(input_str):
        for c in input_str:
            if c in s1:
                return True

        return False

    if not check_vietnameese(s):
        s = re.sub(r'[^a-zA-Z0-9\s]', ' ', s)
    else:
        s = re.sub(r'[-§\'#]Ø', ' ', s)

    s = s.strip()
    # Break sentence in the token, remove empty tokens
    tokens = [token for token in s.split(" ") if token != ""]
    # Use the zip function to help us generate n-grams
    # Concatentate the tokens into ngrams and return
    ngrams = zip(*[tokens[i:] for i in range(n)])
    return [" ".join(ngram) for ngram in ngrams]


def get_futures(s, list_vocabs):
    fea = []
    for index in range(0, len(list_vocabs)):
        check = [i in list_vocabs[index] for i in generate_ngrams(s, index + 1)]
        fea.append(1.0 * sum(check) / (len(check) + 1e-6))
    return fea


def detect_numbers(text):
    phone_regex = re.compile(r"(\+420)?\s*?(\d{3})\s*?(\d{3})\s*?(\d{3})")
    if len(phone_regex.findall(text)):
        return [1.0]
    else:
        return [0.0]


def is_contain_date(text):
    try:
        dparser.parse(text, fuzzy=True)
        return [1.0]
    except:
        return [0.0]
