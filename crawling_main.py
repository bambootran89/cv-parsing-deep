import requests
from bs4 import BeautifulSoup
import time
import wget

def make_soup(url):
    html = requests.get(url)
    return BeautifulSoup(html.content, "html.parser")


for i in range(11, 1000, 1):
    url = "https://www.overleaf.com/latex/templates/tagged/cv/page/%d" % i
    s = make_soup(url)
    try:
        print("working on %s" % url )
        for item in s.find_all('div',attrs={"class":"template-thumbnail"}):
            cv_url = "https://www.overleaf.com"+item.find('a')['href']
            cv = make_soup(cv_url)
            pdf = cv.find_all('a',attrs={"class":"btn btn-success cta-link"})
            if len(pdf)>0:
                pdf = pdf[-1]['href']
                print('downloading %s' % pdf)
                wget.download(pdf, 'downloads/%s' % (pdf.split("/")[-1]))
    except:
        print("can not do for %d" % i)
        pass
    #time.sleep(0.1)