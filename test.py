from qdrant_client import QdrantClient, models

collection_name = 'langchain_docs'
url = 'http://localhost:6333'

client = QdrantClient(url=url)

# import time

# try:
#     client.delete_collection(collection_name=collection_name)
#     print("Delete call returned successfully")
# except Exception as e:
#     print(f"Delete FAILED: {e}")

# # Дайте время на применение
# time.sleep(1) 

# print("Exists after delete:", client.collection_exists(collection_name))
print(client.collection_exists(collection_name=collection_name))