from dateutil.parser import parse
import re
from datetime import datetime
import unicodedata


def date_parsing(value, end=None):
    value = unicodedata.normalize("NFD",value).split(" ")
    end_date = ""
    start_date = ""
    for i in range(len(value)):
        v = " ".join(value[i:])
        try:
            end_date = parse(v, fuzzy_with_tokens=True)
            break
        except:
            pass
    for i in range(1,len(value)+1)[::-1]:
        v = " ".join(value[:i])
        try:
            start_date = parse(v, fuzzy_with_tokens=True)
            break
        except:
            pass

    if isinstance(start_date, tuple):
        start_date = start_date[0].strftime("%d/%m/%Y")
    if isinstance(end_date, tuple):
        end_date = end_date[0].strftime("%d/%m/%Y")

    value = unicodedata.normalize("NFD", " ".join(value).lower())
    if len(re.findall('present|now|hiện tại', value)) > 0:
        if end_date == start_date and start_date != "":
            if end is None:
                end_date = datetime.now().strftime("%d/%m/%Y")
            else:
                end_date = end.strftime("%d/%m/%Y")

    if start_date == end_date:
        end_date = ""

    if start_date !="":
        if end_date=="":
            return [start_date]
        else:
            return ["%s-%s" % (start_date,end_date)]

    else:
        return []


if __name__ == '__main__':
    print(date_parsing("13/08/2019"))





