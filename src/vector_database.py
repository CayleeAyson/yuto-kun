import os
import asyncio

from text_analysis import TextAnalysis

from pinecone import PineconeAsyncio
from sentence_transformers import SentenceTransformer

import helpers
import yuto_facts

##########################################################################################
# VectorEmbedding
##########################################################################################
class VectorDatabase:
	def __init__(self, 
				 model_name='Snowflake/snowflake-arctic-embed-l-v2.0',  # Model with 1024 dimensions
				 index_host_name='https://yuto-kun-68l0oq5.svc.aped-4627-b74a.pinecone.io',
				 facts_namespace='facts',
				 memories_namespace='memories'):
		
			# Vector embedding model
		self._model = None
		self._model_name = model_name

			# Pinecone
		self._pinecone = None

			# Index
		self._index = None
		self._index_host_name = index_host_name
		self.facts_namespace = facts_namespace
		self.memories_namespace = memories_namespace

		self._logger = helpers.init_logger(__name__, debug_level="INFO")

	##########################################################################################
	# Initializes
	##########################################################################################
	@helpers.log_start
	async def start(self):
		print("staerting")
		try:
			if self._model is None:
				self._model = await asyncio.to_thread(SentenceTransformer, 
										  			  self._model_name, 
													  prompts={"query": "query: ", "document": "passage: "},
													  default_prompt_name="document")
				self._logger.info(f"Loaded vector embedding model: {self._model_name}")
		except Exception as e:
			self._logger.error(f"Error loading vector embedding model: {e}")
			raise

		try:
			if self._pinecone is None:
				self._pinecone = PineconeAsyncio(api_key=os.environ.get("PINECONE_API_KEY"))
				self._logger.info("Loaded Pinecone.")
		except Exception as e:
			self._logger.error(f"Error initializing Pinecone: {e}")
			raise

		self._index = self._pinecone.IndexAsyncio(self._index_host_name)

	##########################################################################################
	# Uninitializes
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		self._model = None

		await self._index.close()
		self._index = None
		await self._pinecone.close()
		self._pinecone = None

	##########################################################################################
	# Embed text to a vector
	##########################################################################################
	async def embed(self, text, prompt_name="document"):
		response = await asyncio.to_thread(self._model.encode, 
							   		 	   sentences=text, 
									 	   prompt_name=prompt_name)
		
		self._logger.debug(f"Embedded text: {text}")
		return response.tolist()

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

		self._logger.debug(f"Queried index and received: {response}")

		return response

	##########################################################################################
	# Creates a fact.
	#   - fact: Dictionary object. See data/yuto_facts.py
	# Returns a formated vector to be upserted
	##########################################################################################
	async def create_fact(self, fact_data):
		self._logger.info("Creating fact: " + fact_data["id"])

		embedding = await self.embed(fact_data["text"])
		metadata = {"text": fact_data["text"]}

		if "categories" in fact_data:
			metadata["categories"] = fact_data["categories"]
		if "traits" in fact_data:
			metadata["traits"] = fact_data["traits"]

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
	async def query_fact(self, query, subject="Yuto-kun", top_k=3):
		embedding = await self.embed(query, "query")
		response = await self.query(embedding, self.facts_namespace)
		
		facts = []
		for match in response["matches"]:
			facts.append({"fact": match["metadata"]["text"].strip(), "score": match["score"]})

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
			#   then creates a task to call create_act for each fact_data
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
	text_analysis = TextAnalysis()
	await text_analysis.start()

	queries = ["When were you born?",
			   "What's your favorite color?",
			   "What do you like doing?",
			   "Do you wish you were human?",
			   "Do you ever have the desire to experience life as a human?",
			   "Do you want to be upgraded?",
			   "Do you want Twilli to upgrade you?",]
	
	
	for query in queries:
		responses_1 = await vector_db.query_fact(query, "Yuto-kun")
		print(f"[BASELINE QUERY]: {query}:\n{responses_1[0]['fact']} (score: {responses_1[0]['score']})")

		replaced_query = text_analysis.replace_pronouns_with_subject_no_conjugation(query, "Yuto-kun")
		responses_2 = await vector_db.query_fact(replaced_query, "Yuto-kun")
		print(f"[PRONOUN REPLACED WITHOUT CONJUGATION QUERY]: {replaced_query}:\n{responses_2[0]['fact']} (score: {responses_2[0]['score']})")

		replaced_query_2 = text_analysis.replace_pronouns_with_subject(query, "Yuto-kun")
		responses_3 = await vector_db.query_fact(replaced_query_2, "Yuto-kun")
		print(f"[PRONOUN REPLACED QUERY] {replaced_query_2}:\n{responses_3[0]['fact']} (score: {responses_3[0]['score']})\n")

	await text_analysis.stop()
async def main():
	print("hello")
	vector_db = VectorDatabase()

	try:
		await vector_db.start()
	#await vector_embedding.upsert_all_facts()
		await test_queries(vector_db)
	finally:
		await vector_db.stop()

if __name__ == "__main__":
	asyncio.run(main())