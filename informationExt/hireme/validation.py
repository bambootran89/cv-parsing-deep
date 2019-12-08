from dateutil.parser import parse
import re
from datetime import datetime
import unicodedata


def date_parsing(value, end=None, get_text = False):
    value = unicodedata.normalize("NFD",value).split(" ")
    end_date = ""
    start_date = ""
    left_end = ""
    left_start = ""

    for i in range(len(value)):
        v = " ".join(value[i:])
        try:
            end_date = parse(v, fuzzy_with_tokens=True)
            left_end = end_date[-1][-1]
            break
        except:
            pass
    for i in range(1,len(value)+1)[::-1]:
        v = " ".join(value[:i])
        try:
            start_date = parse(v, fuzzy_with_tokens=True)
            left_start = end_date[-1][0]
            break
        except:
            pass

    if get_text:
        return "%s %s" % (left_start, left_end) if left_start!="" or left_end !="" else " ".join(value)

    if isinstance(start_date, tuple):
        start_date = start_date[0].strftime("%d/%m/%Y")
    if isinstance(end_date, tuple):
        end_date = end_date[0].strftime("%d/%m/%Y")

    value_low= unicodedata.normalize("NFD", " ".join(value).lower())
    if len(re.findall('present|now|hiện tại|nay|current|ongoing', value_low)) > 0:
        if end_date == start_date and start_date != "":
            if end is None:
                end_date = datetime.now().strftime("%d/%m/%Y")
            else:
                end_date = end.strftime("%d/%m/%Y")



    if start_date == end_date:
        end_date = ""

    if start_date != "":
        if end_date == "":

            return [start_date]
        else:
            return ["%s-%s" % (start_date, end_date)]

    else:
        return []


if __name__ == '__main__':
    print(date_parsing("April 2019 - 21/10/2019 YGAME.VN", get_text=True))





