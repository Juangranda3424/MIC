import redis
import os
from dotenv import load_dotenv

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))

def _build_redis_client(host: str, port: int, db: int):
    return redis.StrictRedis(host=host, port=port, db=db, decode_responses=True)

redis_client = _build_redis_client( REDIS_HOST, REDIS_PORT, REDIS_DB)

def test_connection():
    try:
        return redis_client.ping()
    except redis.ConnectionError:
        return False