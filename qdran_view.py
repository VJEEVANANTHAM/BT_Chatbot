from qdrant_client import QdrantClient

client = QdrantClient(
    path=r"D:\Gen_AI\Numpy\qdrant_data"
)

try:
    points, _ = client.scroll(
        collection_name="bt_telecom_support",
        limit=10,
        with_payload=True,
        with_vectors=False
    )

    for p in points:
        print("ID:", p.id)
        print("Payload:", p.payload)
        print("-" * 50)
finally:
    client.close()
