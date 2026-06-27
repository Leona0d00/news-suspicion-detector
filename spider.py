from selenium import webdriver
from selenium.webdriver.edge.options import Options
from selenium.webdriver.edge.service import Service
from bs4 import BeautifulSoup
import pandas as pd
import time
import re
import random

# 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36'


def remove_illegal_characters(text):
    illegal_characters_re = re.compile(r'[\000-\010][\013-\014][\016-\037]')
    return illegal_characters_re.sub('', text)

def extract_content_with_bs(html):
    soup = BeautifulSoup(html, 'html.parser')
    for script in soup(["script", "style"]):
        script.extract()

    text = soup.get_text()
    return text

def spider():
    url = r'https://www.toutiao.com/' 

    options = Options()
    options.add_argument('--headless=new')
    options.add_argument(r'user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) ' \
    'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36 Edg/148.0.0.0')

    service = Service(r'webdriver\edgedriver_win64\msedgedriver.exe')

    driver = webdriver.Edge(service=service, options=options)

    driver.get(url)
    time.sleep(3)

    max_scrolls = 100

    for i in range(max_scrolls):
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(random.uniform(2, 5))
        if i % 7 == 0:
            driver.execute_script("window.scrollTo(0, -300);")
            time.sleep(1)

    html = driver.page_source

    print(html)
    print()

    results_article = re.findall('"feed-card-article-l".*?href="(.*?)".*?aria*-label="(.*?)">', html, re.S)

    print(results_article)
    print()

    data = []
    for result in results_article:
        url = r"https://www.toutiao.com" + result[0]
        print("url: ", url)
        print()
        driver.get(url)
        time.sleep(3)  
        html = driver.page_source  
    
        title = re.search('article-content.*?<h1>(.*?)</h1>', html, re.S)
    
        ans = re.search('article-meta.*?<span>(.*?)</span>.*?noopener">(.*?)</a>', html, re.S)
    
        num = re.search('工具栏.*?点赞(.*?)".*?打开评论面板，(.*?)评论', html, re.S)

        print("title: ", title.group() if title else "none")
        print("ans: ", ans.group() if ans else "none")
        print("num: ", num.group() if num else "none")
        print()

        match = re.search(r'syl-device-pc">(.*?)</article>', html, re.S)
        if match:
            article_html = match.group(1)
        else:
            article_html = ""

            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
    
        content = extract_content_with_bs(article_html)
    
        title_text = title.group(1) if title else ""
        time_text = ans.group(1) if ans else ""
        publisher_text = ans.group(2) if ans else ""
        like_count_text = num.group(1) if num else ""
        comment_count_text = num.group(2) if num else ""
    
        title_text = remove_illegal_characters(title_text)
        time_text = remove_illegal_characters(time_text)
        publisher_text = remove_illegal_characters(publisher_text)
        like_count_text = remove_illegal_characters(like_count_text)
        comment_count_text = remove_illegal_characters(comment_count_text)
        content = remove_illegal_characters(content)
    
        data.append({
            "标题": title_text,
            "时间": time_text,
            "发布者": publisher_text,
            "点赞数": like_count_text,
            "评论数": comment_count_text,
            "正文": content
        })
    
    df = pd.DataFrame(data)
    df.to_csv("result.csv", index=False)
    print("数据已保存到 result.csv")

    driver.quit()

def solve():
    df = pd.read_csv("result.csv")
    df_dropna = df.dropna()
    df_dropna.to_csv("result_dropna.csv", index=False)
    print(f"已清除{len(df) - len(df_dropna)}行，保存到result_dropna.csv")


if __name__ == "__main__":
    spider()
    # solve()