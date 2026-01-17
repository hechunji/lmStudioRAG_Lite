# -*- coding: utf-8 -*-
# LM Studio + chanchain + RAG 构建本地化RAG问答系统的 Lite型项目的 示例代码
# 适配 LM Studio 1.2.3 版本及以上，简化嵌入模型调用逻辑
# 适用于初学者和轻量级应用场景
# 作者：iLearnAI
# 版本：v1.0
# 日期：2026-01-16
# 说明：本代码仅供学习和参考，请勿用于商业用途
# 注意：请确保已在LM Studio中下载并加载所需模型
# 环境：Python 3.1.3+，LangChain 1.2.3，requests，scikit-learn
# 运行前请安装依赖：



import os
import numpy as np
import requests
import socket
from typing import List, Dict, Any

import torch
# 为旧版本 PyTorch 添补缺失的 is_initialized 函数
if not hasattr(torch.distributed, 'is_initialized'):
    def _mock_is_initialized():
        return False
    torch.distributed.is_initialized = _mock_is_initialized

from sklearn.metrics.pairwise import cosine_similarity

# LangChain 1.2.3 核心组件
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.messages import HumanMessage, SystemMessage

# ===================== 核心配置 =====================
# LM Studio 配置
LM_STUDIO_HOST = "localhost"
LM_STUDIO_PORT = 1234
LM_STUDIO_MODEL_NAME = "llama-3-8b"
# LM Studio 嵌入模型名（需在LM Studio中下载并加载）
LM_STUDIO_EMBEDDING_MODEL = "text-embedding-all-minilm-l6-v2"

# 文档路径
DOCUMENT_PATH = "./docs/zsk.txt"
# RAG 检索配置
SIMILARITY_THRESHOLD = 0.3  # 语义相似度阈值，建议0.3-0.5
TOP_K = 5  # Top5 检索

# 拼接API地址
LM_STUDIO_CHAT_API_URL = f"http://{LM_STUDIO_HOST}:{LM_STUDIO_PORT}/v1/chat/completions"
LM_STUDIO_EMBED_API_URL = f"http://{LM_STUDIO_HOST}:{LM_STUDIO_PORT}/v1/embeddings"

# ===================== 1. 基于LM Studio的嵌入模型（核心重构） =====================
class LMStudioEmbeddings(Embeddings):
    def __init__(self, host: str = LM_STUDIO_HOST, port: int = LM_STUDIO_PORT, model_name: str = LM_STUDIO_EMBEDDING_MODEL):
        self.api_url = f"http://{host}:{port}/v1/embeddings"
        self.model_name = model_name
        # 预检嵌入API是否可用
        self._check_embedding_api()
    
    def _check_embedding_api(self):
        """预检LM Studio的Embeddings API是否可用"""
        try:
            test_text = "测试嵌入API"
            self.embed_query(test_text)
            print(f"✅ LM Studio Embeddings API 连接成功（模型：{self.model_name}）")
        except Exception as e:
            raise RuntimeError(
                f"❌ 无法连接LM Studio Embeddings API：{str(e)}\n"
                "请检查：\n"
                "1. LM Studio已下载并加载 {self.model_name} 嵌入模型\n"
                "2. LM Studio Local Server已启动\n"
                "3. 嵌入模型名与LM Studio中加载的完全一致"
            )
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量生成文档嵌入向量"""
        embeddings = []
        # 分批处理（避免单次请求文本过多）
        batch_size = 10
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            headers = {"Content-Type": "application/json"}
            data = {
                "model": self.model_name,
                "input": batch_texts
            }
            try:
                response = requests.post(
                    self.api_url,
                    json=data,
                    headers=headers,
                    timeout=30
                )
                response.raise_for_status()
                batch_embeddings = [item["embedding"] for item in response.json()["data"]]
                embeddings.extend(batch_embeddings)
            except Exception as e:
                raise Exception(f"批量生成嵌入失败（批次{i//batch_size+1}）：{str(e)}")
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """生成单个查询的嵌入向量"""
        if not text.strip():
            return []
        
        headers = {"Content-Type": "application/json"}
        data = {
            "model": self.model_name,
            "input": text.strip()
        }
        
        try:
            response = requests.post(
                self.api_url,
                json=data,
                headers=headers,
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            return result["data"][0]["embedding"]
        except requests.exceptions.HTTPError as e:
            error_detail = e.response.text if hasattr(e.response, 'text') else ""
            raise Exception(f"HTTP错误 {e.response.status_code}：{error_detail}")
        except Exception as e:
            raise Exception(f"生成查询嵌入失败：{str(e)}")

# ===================== 2. 自定义语义检索器（复用原逻辑） =====================
class SemanticVectorRetriever(BaseRetriever):
    documents: List[Document]
    embeddings: LMStudioEmbeddings
    similarity_threshold: float
    top_k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        # 生成查询向量和文档向量
        query_vec = self.embeddings.embed_query(query)
        doc_texts = [doc.page_content for doc in self.documents]
        doc_vecs = self.embeddings.embed_documents(doc_texts)
        
        # 计算余弦相似度
        similarities = cosine_similarity([query_vec], doc_vecs)[0].tolist()
        
        # 过滤+排序
        doc_with_sim = list(zip(self.documents, similarities))
        filtered_docs = [
            (doc, sim) for doc, sim in doc_with_sim
            if sim >= self.similarity_threshold
        ]
        # 按相似度降序排序
        sorted_docs = sorted(filtered_docs, key=lambda x: x[1], reverse=True)
        # 取Top K
        top_docs = [doc for doc, sim in sorted_docs[:self.top_k]]
        
        # 打印详细检索日志
        print(f"\n【语义检索结果】共匹配到 {len(filtered_docs)} 个相关文档（阈值：{self.similarity_threshold}），选取前{len(top_docs)}个：")
        for i, (doc, sim) in enumerate(sorted_docs[:self.top_k]):
            print(f"  文档{i+1}（相似度：{sim:.4f}）：{doc.page_content}")
        
        return top_docs

# ===================== 3. LM Studio 连接预检 + 调用函数 =====================
def check_lm_studio_connection() -> bool:
    print(f"\n【连接预检】正在检查 LM Studio 服务：{LM_STUDIO_HOST}:{LM_STUDIO_PORT}")
    
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)
        result = sock.connect_ex((LM_STUDIO_HOST, LM_STUDIO_PORT))
        sock.close()
        
        if result != 0:
            print(f"❌ 错误：端口 {LM_STUDIO_PORT} 未开放！")
            print("  解决方法：")
            print("  1. 打开LM Studio → 左侧「Local Server」→ 点击「Start Server」启动服务")
            print("  2. 确认LM Studio的Local Server端口和代码中 LM_STUDIO_PORT 一致（默认1234）")
            return False
    except Exception as e:
        print(f"❌ 错误：无法连接到 {LM_STUDIO_HOST}，原因：{str(e)}")
        return False
    
    try:
        # 检查模型列表
        response = requests.get(f"http://{LM_STUDIO_HOST}:{LM_STUDIO_PORT}/v1/models", timeout=5)
        if response.status_code != 200:
            print(f"❌ 错误：LM Studio API返回异常状态码：{response.status_code}")
            return False
        
        models = response.json().get("data", [])
        model_names = [m.get("id") for m in models]
        # 检查LLM模型和嵌入模型是否都加载
        llm_ok = LM_STUDIO_MODEL_NAME in model_names
        embed_ok = LM_STUDIO_EMBEDDING_MODEL in model_names
        
        if not llm_ok:
            print(f"❌ 错误：LM Studio中未加载LLM模型「{LM_STUDIO_MODEL_NAME}」！")
            print(f"  当前加载的模型：{model_names}")
        if not embed_ok:
            print(f"❌ 错误：LM Studio中未加载嵌入模型「{LM_STUDIO_EMBEDDING_MODEL}」！")
            print(f"  当前加载的模型：{model_names}")
        
        if not (llm_ok and embed_ok):
            print("  解决方法：在LM Studio中加载对应模型后，重启Local Server")
            return False
        
    except Exception as e:
        print(f"❌ 错误：API访问失败，原因：{str(e)}")
        print("  解决方法：确认LM Studio的Local Server已启动，且模型已加载")
        return False
    
    print("✅ LM Studio 连接预检通过！")
    return True

def lm_studio_llm(prompt_input: Any) -> str:
    if hasattr(prompt_input, 'to_messages'):
        messages = prompt_input.to_messages()
        prompt_str = ""
        for msg in messages:
            if isinstance(msg, SystemMessage):
                prompt_str += msg.content + "\n"
            elif isinstance(msg, HumanMessage):
                prompt_str += msg.content
    elif isinstance(prompt_input, str):
        prompt_str = prompt_input
    else:
        prompt_str = str(prompt_input)
    
    context_part = prompt_str.split('上下文：')[-1].split('用户问题：')[0].strip()
    query_part = prompt_str.split('用户问题：')[-1].strip()

    final_prompt = f"""### 严格遵守以下规则回答问题 ###
1. 你的回答必须100%来自下方的「参考文档」，绝对不能编造任何信息；
2. 如果参考文档中没有相关内容，只允许回答："无法从参考文档中找到答案"；
3. 回答要结合所有相关文档的信息，不要遗漏关键内容；
4. 只回答问题本身，不要解释、不要补充、不要反问。

### 参考文档 ###
{context_part}

### 用户问题 ###
{query_part}"""
    
    headers = {"Content-Type": "application/json"}
    data = {
        "model": LM_STUDIO_MODEL_NAME,
        "messages": [{"role": "user", "content": final_prompt}],
        "temperature": 0.0,
        "max_tokens": 1000,
        "top_p": 1.0,
        "stream": False,
        "stop": None,
        "n": 1
    }
    
    try:
        print(f"\n【最终发送给LM Studio的Prompt】：")
        print("-"*50)
        print(final_prompt)
        print("-"*50)
        
        response = requests.post(
            LM_STUDIO_CHAT_API_URL, 
            json=data, 
            headers=headers, 
            timeout=60
        )
        response.raise_for_status()
        
        result = response.json()
        if "choices" not in result or len(result["choices"]) == 0:
            return "❌ 错误：LM Studio返回无有效回答"
        return result["choices"][0]["message"]["content"].strip()
    
    except requests.exceptions.ConnectionError:
        return f"""❌ 连接失败：无法连接到 {LM_STUDIO_CHAT_API_URL}
        请检查：
        1. LM Studio的Local Server是否已启动
        2. 端口 {LM_STUDIO_PORT} 是否被占用
        3. 防火墙是否阻止了本地端口访问"""
    
    except requests.exceptions.Timeout:
        return f"❌ 超时错误：连接到 {LM_STUDIO_CHAT_API_URL} 超时（60秒）"
    
    except requests.exceptions.HTTPError as e:
        error_detail = e.response.text if hasattr(e.response, 'text') else "无详细信息"
        return f"❌ HTTP错误：{e.response.status_code} - {error_detail}"
    
    except Exception as e:
        return f"❌ 未知错误：{str(e)}"

def lm_studio_direct_qa(query: str) -> str:
    prompt_str = f"""请直接回答以下问题，回答要简洁、准确：
问题：{query}"""
    
    headers = {"Content-Type": "application/json"}
    data = {
        "model": LM_STUDIO_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt_str}],
        "temperature": 0.2,
        "max_tokens": 800,
        "top_p": 0.9,
        "stream": False,
        "stop": None,
        "n": 1,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0
    }
    
    try:
        print(f"\n【调用LM Studio（纯问答模式）】模型：{LM_STUDIO_MODEL_NAME}")
        print(f"【用户问题】：{query}")
        response = requests.post(
            LM_STUDIO_CHAT_API_URL, 
            json=data, 
            headers=headers, 
            timeout=60
        )
        print(f"【请求体】：{str(data)[:300]}...")
        response.raise_for_status()
        
        result = response.json()
        if "choices" not in result or len(result["choices"]) == 0:
            return "❌ 错误：LM Studio返回无有效回答"
        return result["choices"][0]["message"]["content"]
    
    except requests.exceptions.HTTPError as e:
        error_detail = e.response.text if hasattr(e.response, 'text') else "无详细信息"
        return f"""❌ 纯问答模式调用失败：{e.response.status_code} Client Error
        错误详情：{error_detail}
        排查建议：
        1. 确认模型名「{LM_STUDIO_MODEL_NAME}」和LM Studio加载的完全一致（大小写/后缀）
        2. 检查LM Studio的Local Server是否为最新版本
        3. 简化问题内容，避免特殊字符"""
    
    except Exception as e:
        return f"❌ 纯问答模式调用失败：{str(e)}"

# ===================== 4. 构建RAG链路（适配新嵌入模型） =====================
def build_rag_chain() -> Any:
    if not os.path.exists(DOCUMENT_PATH):
        print(f"⚠️ 文档路径不存在 {DOCUMENT_PATH}，强制创建示例文档！")
        os.makedirs(os.path.dirname(DOCUMENT_PATH), exist_ok=True)
        with open(DOCUMENT_PATH, "w", encoding="utf-8") as f:
            f.write("《何季》是hsr写的童话故事，创作于2025年10月1日。\n")
            f.write("该故事的主题是秋天的美好，全文共800字。\n")
            f.write("hsr是一位儿童文学作家，擅长写自然主题的童话。\n")
            f.write("《何季》的主角是一只小松鼠，它在秋天收集松果。\n")
            f.write("这个故事在2025年儿童文学大赛中获得了优秀奖。\n")
            f.write("hsr创作《何季》的灵感来自于家乡的秋日森林。\n")
            f.write("《何季》的插画由知名插画师小夏绘制。\n")
            f.write("该故事已被翻译成3种语言，在海外出版。")
    
    loader = TextLoader(DOCUMENT_PATH, encoding="utf-8")
    documents = loader.load()
    print(f"\n【文档加载验证】：")
    print(f"  文档路径：{DOCUMENT_PATH}")
    print(f"  文档原始内容：{documents[0].page_content}")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=40,
        chunk_overlap=8,
        separators=["。", "！", "？", "\n", "；", "，"],
        length_function=len
    )
    doc_splits = text_splitter.split_documents(documents)
    print(f"  分割后文本块数量：{len(doc_splits)}")
    for i, split in enumerate(doc_splits):
        print(f"  文本块{i+1}：{split.page_content}")
    
    # 使用LM Studio嵌入模型
    embeddings = LMStudioEmbeddings()
    retriever = SemanticVectorRetriever(
        documents=doc_splits,
        embeddings=embeddings,
        similarity_threshold=SIMILARITY_THRESHOLD,
        top_k=TOP_K
    )
    
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            """上下文：
{context}

用户问题：
{query}"""
        )
    ])
    
    rag_chain = (
        {
            "context": retriever | (lambda docs: "\n\n".join([f"文档{i+1}：{d.page_content}" for i, d in enumerate(docs)])),
            "query": RunnablePassthrough()
        }
        | prompt_template
        | RunnableLambda(lm_studio_llm)
    )
    
    return rag_chain

# ===================== 5. 交互式主程序 =====================
def main():
    # 先预检LM Studio连接
    if not check_lm_studio_connection():
        return
    
    # 构建RAG链路
    try:
        rag_chain = build_rag_chain()
    except RuntimeError as e:
        print(f"\n❌ RAG链路构建失败：{str(e)}")
        return
    
    print("\n" + "="*80)
    print("🎯 问答模式选择（语义检索 Top5）")
    print("="*80)
    print("1. RAG模式（基于本地文档语义检索）")
    print("2. 纯问答模式（无RAG，直接调用LM Studio）")
    print("3. 退出程序")
    print("="*80)
    
    while True:
        try:
            choice = input("\n请选择模式（输入1/2/3）：").strip()
            if choice == "3":
                print("👋 程序已退出！")
                break
            elif choice == "1":
                user_query = input("\n请输入你的问题（RAG模式）：").strip()
                if not user_query:
                    print("⚠️ 问题不能为空，请重新输入！")
                    continue
                print("\n" + "-"*80)
                print("【RAG模式回答】：")
                result = rag_chain.invoke(user_query)
                print(result)
                print("-"*80)
            elif choice == "2":
                user_query = input("\n请输入你的问题（纯问答模式）：").strip()
                if not user_query:
                    print("⚠️ 问题不能为空，请重新输入！")
                    continue
                print("\n" + "-"*80)
                print("【纯问答模式回答】：")
                result = lm_studio_direct_qa(user_query)
                print(result)
                print("-"*80)
            else:
                print("❌ 无效选择，请输入1/2/3！")
        except KeyboardInterrupt:
            print("\n\n👋 程序被用户中断，已退出！")
            break
        except Exception as e:
            print(f"\n❌ 程序运行出错：{str(e)}")

if __name__ == "__main__":
    main()