import pytest

from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import DIMS
from tests.contract.store_contract import StoreContract


class TestInMemoryStore(StoreContract):
    @pytest.fixture
    def store(self) -> InMemoryChunkStore:
        return InMemoryChunkStore(DIMS)
