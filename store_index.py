import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from src.helper import download_embeddings, filter_to_minimal_docs, load_pdf_files, text_split


load_dotenv()


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["PERPLEXITY_API_KEY"] = PERPLEXITY_API_KEY


extracted_data = load_pdf_files(r"D:\Projects\Medical_chatbot_aws\Medical-chatbot\data")
minimal_docs = filter_to_minimal_docs(extracted_data)
text_chunks = text_split(minimal_docs)


embedding = download_embeddings()


pc = Pinecone(
   api_key = PINECONE_API_KEY
)



index_name = "medical-chatbot"

if not pc.has_index(index_name):
    pc.create_index(

        name = index_name,
        dimension = 384,
        metric = "cosine",
        spec = ServerlessSpec(cloud = "aws", region = "us-east-1")

    )


index = pc.Index(index_name)




# docsearch = PineconeVectorStore.from_documents(

#     documents = text_chunks,
#     embedding = embedding,
#     index_name = index_name
# )



# for loading existing index

from langchain_pinecone import PineconeVectorStore

docsearch = PineconeVectorStore.from_existing_index(

    embedding = embedding,
    index_name = index_name
)


print(docsearch)
print("completed!")