import re
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import glob
from typing import List, Dict
from langchain_core.prompts import PromptTemplate
import hashlib
import pandas as pd
from tqdm import tqdm
from langchain_community.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_deepseek import ChatDeepSeek
import dotenv
dotenv.load_dotenv()

# 加载interview_qa_data目录下的题库md文件，采用递归方式，这样以后添加题库再运行一次就行了
def find_all_md(root_dir: str = "./interview_qa_data") -> List[str]:
    """递归查找所有Markdown文件"""
    return glob.glob(os.path.join(root_dir, "**/*.md"), recursive=True)

# 对单个md文件切分
def parse_md_to_qa_blocks(md_path: str) -> List[Dict[str, str]]:
    """
    解析 Markdown 文件，按 '## ' 分割每个题目。
    返回列表 [{question, answer, tags, source_file}]
    """
    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 按 "## " 切割，第一个 block 可能是标题或空，丢弃
    blocks = [b.strip() for b in content.split('\n## ') if b.strip()]
    # 第一个 block 如果以 '#' 开头但不是 '## '，说明是文件标题，可保留或丢弃，此处保留
    qa_list = []
    for block in blocks:
        if not block.startswith('#'):
            continue  # 不是题目块，跳过
        lines = block.split('\n', 1)
        type(lines)
        question = lines[0].lstrip('#').strip()  # 去掉井号，得到问题
        answer_body = lines[1].strip() if len(lines) > 1 else ""

        # 智能提取标签（支持多种写法：标签: ... / Tags: ... / [标签]）
        tags = "未分类"
        # 1. 匹配 "标签：xxx" 或 "标签: xxx"
        tag_match = re.search(r'标签\s*[:：]\s*(.*)', answer_body, re.IGNORECASE)
        if tag_match:
            tags = tag_match.group(1).strip()
            # 从答案中移除标签行，保持答案纯净
            answer_body = re.sub(r'\n?标签\s*[:：].*', '', answer_body).strip()
        else:
            # 2. 匹配行首的 "#标签" 或 "[标签]"
            tag_match2 = re.search(r'^#(\S+)', answer_body, re.MULTILINE)  # 如 #深度学习
            if tag_match2:
                tags = tag_match2.group(1)
                answer_body = re.sub(r'\n?^#\S+.*', '', answer_body, flags=re.MULTILINE).strip()

        # 过滤空问题或空答案
        if not question or len(answer_body) < 10:  # 答案太短视为无效
            continue

        qa_list.append({
            "question": question,
            "answer": answer_body,
            "tags": tags,
            "source_file": os.path.basename(md_path)
        })
    return qa_list


def load_all_qa_blocks(root_dir: str) -> pd.DataFrame:
    md_files = find_all_md(root_dir)
    all_blocks = []
    for md_file in tqdm(md_files, desc="扫描Markdown文件"):
        try:
            blocks = parse_md_to_qa_blocks(md_file)
            all_blocks.extend(blocks)
        except Exception as e:
            print(f"警告：解析 {md_file} 失败，原因: {e}")

    df = pd.DataFrame(all_blocks, columns=["question", "answer", "tags", "source_file"])
    return df


def semantic_deduplicate(df: pd.DataFrame, threshold: float = 0.85) -> pd.DataFrame:
    """
    不仅精确去重，还用 TF-IDF 向量检测语义相似的问题，防止“过拟合”与“overfitting”重复。
    保留第一个出现的。
    """
    if df.empty:
        return df

    # 第一步：精确去重（question 文本完全相同）
    df = df.drop_duplicates(subset=['question']).reset_index(drop=True)

    # 第二步：计算 TF-IDF 矩阵，找出相似问题对
    questions = df['question'].tolist()
    vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b', max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(questions)

    # cosine_similarity 返回对称矩阵，只考虑上三角
    n = len(questions)
    to_drop = set()
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    for i in range(n):
        if i in to_drop:
            continue
        for j in range(i + 1, n):
            if j in to_drop:
                continue
            if sim_matrix[i][j] >= threshold:
                # 保留较长的答案（认为信息更全），丢弃短的
                if len(df.at[i, 'answer']) >= len(df.at[j, 'answer']):
                    to_drop.add(j)
                else:
                    to_drop.add(i)
                    break  # i 被丢弃，跳出内层循环，不再用它比较后续
    if to_drop:
        df = df.drop(index=list(to_drop)).reset_index(drop=True)
    return df


def clean_qa_data(df: pd.DataFrame) -> pd.DataFrame:
    # 去除完全重复的 answer（同一答案对应的不同问题保留一个）
    df = df.drop_duplicates(subset=['answer']).reset_index(drop=True)

    # 剔除 question 或 answer 为 NaN 的行
    df = df.dropna(subset=['question', 'answer'])

    # 剔除答案纯为标点/空白/无效词（如"略"、"无"）
    invalid_answers = ['略', '无', '...', '同上', '待补充', '无答案']
    df = df[~df['answer'].isin(invalid_answers)]

    # 去除首尾多余空白
    df['question'] = df['question'].str.strip()
    df['answer'] = df['answer'].str.strip()

    # 统一编码规范（全角转半角等，按需扩展）
    df['question'] = df['question'].str.replace('？', '?').str.replace('！', '!').str.replace('；', ';')

    return df


def df_to_documents(df: pd.DataFrame) -> List[Document]:
    docs = []
    for _, row in df.iterrows():
        # 构建一段可检索文本（包含问题和答案，让向量表征更全面）
        content = f"【问题】{row['question']}\n【答案】{row['answer']}"
        metadata = {
            "source": row['source_file'],
            "tags": row['tags'],
            "question": row['question']      # 可单独用于显示
        }
        # 用问题文本的 hash 作为唯一 ID，便于后续更新/删除
        doc_id = hashlib.md5(row['question'].encode()).hexdigest()
        docs.append(Document(page_content=content, metadata=metadata, id=doc_id))
    return docs


def build_vectorstore_from_md_folder(
        data_dir: str = "./interview_qa_data",
        persist_dir: str = "./chroma_interview_db",
        chunk_size: int = 600,
        chunk_overlap: int = 100
):
    # Step 1: 加载并清洗
    raw_df = load_all_qa_blocks(data_dir)
    print(f"共解析出 {len(raw_df)} 道题目（去重前）")

    # Step 2: 清洗
    cleaned_df = clean_qa_data(raw_df)
    print(f"清洗后剩余 {len(cleaned_df)} 道")

    # Step 3: 语义去重
    dedup_df = semantic_deduplicate(cleaned_df, threshold=0.85)
    print(f"语义去重后剩余 {len(dedup_df)} 道")

    # Step 4: 生成 Document
    documents = df_to_documents(dedup_df)

    # 可选：长文本切分（防止单个答案过长超出嵌入模型限制）
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n", "。", "！", "？", "；", "，", " ", ""]
    )
    split_docs = text_splitter.split_documents(documents)

    print(f"切分后得到 {len(split_docs)} 个文本块")

    # Step 5: 初始化嵌入并创建 Chroma 向量库
    embedding = HuggingFaceEmbeddings(
        model_name="./models/text2vec-base-chinese",  # 或绝对路径
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding,
        persist_directory=persist_dir
    )
    vectorstore.persist()
    print(f"向量库已保存至 {persist_dir}，总向量数：{vectorstore._collection.count()}")
    return vectorstore



if __name__ == "__main__":
    prompt = PromptTemplate.from_template("""
    你是一个面试题解答助手。请根据以下参考题目回答用户的问题。
    如果参考内容中没有明确答案，请如实告知。

    参考题目：
    {context}

    用户问题：{input}
    """)
    vectorstore = build_vectorstore_from_md_folder(
        data_dir="./interview_qa_data",   # 你的 Markdown 题库文件夹
        persist_dir="./chroma_interview_db"
    )

    llm = ChatDeepSeek(
        model='deepseek-chat',
        temperature=0.1
    )

    retriever = vectorstore.as_retriever(
        search_type='similarity',
        search_kwargs={"k":3}  # 返回最相关的3个题目
    )

    qa_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=prompt,
    )
    # 测试检索
    result = qa_chain.invoke({"input": "什么是过拟合？"})
    print(result['result'])
    for doc in result['source_documents']:
        print("参考来源:", doc.metadata)

