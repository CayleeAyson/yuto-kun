import os
import asyncio

from text_analysis import TextAnalysis

from pinecone import PineconeAsyncio
from text_analysis import TextAnalysis

import helpers
import yuto_facts

##########################################################################################
# VectorEmbedding
##########################################################################################
class VectorDatabase:
	def __init__(self, 
				 index_host_name='https://yuto-kun-68l0oq5.svc.aped-4627-b74a.pinecone.io',
				 facts_namespace='facts',
				 memories_namespace='memories'):

			# Pinecone
		self._pinecone = None

			# Index
		self._index = None
		self._index_host_name = index_host_name
		self.facts_namespace = facts_namespace
		self.memories_namespace = memories_namespace

		self._text_analysis = TextAnalysis()
		self._logger = helpers.init_logger(__name__, debug_level="INFO")

	##########################################################################################
	# Initializes
	##########################################################################################
	@helpers.log_start
	async def start(self):
		try:
			if self._pinecone is None:
				self._pinecone = PineconeAsyncio(api_key=os.environ.get("PINECONE_API_KEY"))
				self._logger.info("Loaded Pinecone.")
		except Exception as e:
			self._logger.error(f"Error initializing Pinecone: {e}")
			raise

		self._index = self._pinecone.IndexAsyncio(self._index_host_name)

		if __name__ == "__main__":
			await self._text_analysis.start()

	##########################################################################################
	# Uninitializes
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		await self._index.close()
		self._index = None
		await self._pinecone.close()
		self._pinecone = None

	##########################################################################################
	# Upserts a vector to the index
	##########################################################################################
	async def upsert(self, vectors, namespace):
		await self._index.upsert(vectors, namespace)
		self._logger.info(f"Upserted {len(vectors)} vectors to namespace: {namespace}")

	##########################################################################################
	# Queries the index for a vector
	##########################################################################################
	async def query(self, vector, namespace=None, filter={}, include_metadata=True, top_k=3):
		response = await self._index.query(vector=vector, 
										   namespace=namespace,
										   include_metadata=include_metadata, 
										   top_k=top_k,
										   filter=filter)

		self._logger.debug(f"Queried and received: {response}")

		return response

	##########################################################################################
	# Creates a fact.
	#   - fact: Dictionary object. See data/yuto_facts.py
	# Returns a formated vector to be upserted
	##########################################################################################
	async def create_fact(self, fact_data):
		self._logger.info("Creating fact: " + fact_data["id"])

		embedding = await self._text_analysis.embed(fact_data["text"])
		metadata = {"text": fact_data["text"]}

		if "categories" in fact_data:
			metadata["categories"] = fact_data["categories"]
		if "traits" in fact_data:
			metadata["traits"] = fact_data["traits"]
		if "addendum" in fact_data:
			metadata["addendum"] = fact_data["addendum"]
		if "explicate" in fact_data:
			metadata["explicate"] = fact_data["explicate"]

		fact_vector = {"id": fact_data["id"], 
					   "values": embedding,
					   "metadata": metadata}
		
		return fact_vector

	##########################################################################################
	# Creates a memory
	##########################################################################################
	async def create_memory(self):
		pass
	
	##########################################################################################
	# Takes in a query, reformats it in a way to produce good results
	#   - query: statement or question
	#   - subject: subject of statement or question
	#   - returns a list of responses and their correspopnding similarity scores
	##########################################################################################
	async def query_fact(self, query:str, top_k=3):
			# Remove any speaker prefixes
		if ":" in query:
			query = query.split(":", 1)[1].strip()

		embedding = await self._text_analysis.embed(query, "query")
		response = await self.query(embedding, self.facts_namespace, top_k=top_k)
		
		self._logger.debug(f"Query: {query}")

			# Check if anything comes up with explicate
			# If it does, find more facts in the same category
		for match in response["matches"]:
			if "explicate" in match["metadata"]:
				metadata_filter = {"categories": {"$in": match["metadata"]["categories"]}}

				new_response = await self.query(embedding, 
											self.facts_namespace,
											filter=metadata_filter,
											include_metadata=True,
											top_k=10)
				
				for new_match in new_response["matches"]:
					new_match["score"] += 3

				response = new_response

		facts = []
		for match in response["matches"]:
			fact = {"text": match["metadata"]["text"], 
		            "score": match["score"], 
					"categories": match["metadata"]["categories"], 
					"traits": match["metadata"]["traits"]}

			if "addendum" in match["metadata"]:
				fact["text"] += " " + match["metadata"]["addendum"]
			facts.append(fact)

		return facts

	##########################################################################################
	# Upserts the entire fact dataset
	##########################################################################################
	async def upsert_all_facts(self):
		self._logger.info("Upserting all facts...")
		
			#  ** is dictionary unpacking
			# {**fact_data, "id": f"fact_{i}"} unpacks the fact_data dictionary, 
			#   then creates a new dictionary, adding the "id" field. 
			# For every fact_data in facts_data, it does this,
			#   then creates a task to call create_fact for each fact_data
			#   then, puts it all in a list of tasks.
			# Finally, it awaits for every task to be done before putting all
			#   the results into fact_vectors
		tasks = [
			asyncio.create_task(self.create_fact({**fact_data, "id": f"fact_{i}"}))
			for i, fact_data in enumerate(yuto_facts.facts_data, start=1)
		]
		fact_vectors = await asyncio.gather(*tasks)
		
		await self.upsert(fact_vectors, self.facts_namespace)

##########################################################################################
# Test functions
##########################################################################################
async def test_queries(vector_db: VectorDatabase):
	queries = ["When were Yuto born?",
				"When were Yuto-kun born?"]

	for query in queries:
		responses = await vector_db.query_fact(query)
		
		print(f"[Query]: {query}")
		for response in responses:
			print(f"{response['fact']} (score: {response['score']})")

async def main():
	vector_db = VectorDatabase()

	try:
		await vector_db.start()
		await vector_db.upsert_all_facts()
		await test_queries(vector_db)
	finally:
		await vector_db.stop()

if __name__ == "__main__":
	asyncio.run(main())