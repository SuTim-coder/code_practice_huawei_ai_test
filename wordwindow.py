import sys
import collections
import io

def wordlist(corpus,queries):
    wordlist = {}
    word_id = 0
    for doc in corpus:
        words = doc.lower().split()
        for word in words:
            if word not in wordlist:
                wordlist[word] = word_id
                word_id += 1

    for query_times,query_content in queries:
        words = query_content.lower().split()
        for word in words:
            if word not in wordlist:
                wordlist[word] = word_id
                word_id += 1
    
    return wordlist
    
def read():
    N = int(sys.stdin.readline().strip())
    corpus = []
    for i in range(N):
        doc = sys.stdin.readline().strip()
        corpus.append(doc)
    K = int(sys.stdin.readline().strip())
    P = int(sys.stdin.readline().strip())
    queries = []
    for i in range(P):
        doc = sys.stdin.readline().strip()
        parts = doc.split(" ",1)
        t = int(parts[0])
        c = parts[1]
        queries.append((t,c))
    return corpus,K,P,queries

if __name__ == "__main__":
    # 模拟标准输入
    input_str = """5
long short term memory
data science
natural language processing
python for data science
a tutorial on python
3
3
2 natural language
4 python data science
4 long short term memory
"""
    # 将模拟的输入字符串赋给sys.stdin，这样你的read_input()函数就能像平时一样工作
    sys.stdin = io.StringIO(input_str)

    # 在这里调用你封装好的read_input函数
    corpus, K, P, queries = read()

    # 打印读取到的数据，以便你检查是否正确
    print("文档集合:", corpus)
    print("窗口大小 K:", K)
    print("查询次数 P:", P)
    print("查询列表:", queries)
    
    # 调用你的词表构建函数
    vocab = wordlist(corpus, queries)
    print("\n构建的词表:", vocab)
