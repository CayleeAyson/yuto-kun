import os
import asyncio

from text_analysis import TextAnalysis

from pinecone import PineconeAsyncio
from text_analysis import TextAnalysis

import helpers
import yuto_facts

import datetime
from datetime import datetime, timezone, timedelta, date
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

		self._current_memory_id = 9999999999
	
		self._text_analysis = TextAnalysis()
		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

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
		self._current_chunk_memory_id = (await self._index.describe_index_stats())["namespaces"]["memories"]["vector_count"]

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

		fact_vector = {"id": f"fact_{fact_data['id']}", 
					   "values": embedding,
					   "metadata": metadata}
		
		return fact_vector

	##########################################################################################
	# Creates a memory
	#  - Returns a formated vector to be upserted
	##########################################################################################
	async def create_memory(self, memory_text:str, memory_type:str, timestamp:datetime, memory_id=None):
		if memory_id is not None:
			memory_id_to_use = memory_id
		else:
			memory_id_to_use = self._current_memory_id

		self._logger.info(f"Creating memory: {memory_id_to_use}")

		embedding = await self._text_analysis.embed(memory_text)
		memory_vector = {"id": f"memory_{memory_id_to_use}",
						 "values": embedding,
						 "metadata": {"text": memory_text, 
									  "timestamp_iso": timestamp.isoformat() + 'Z',
									  "memory_type": memory_type,
									  "year": timestamp.year,
									  "month": timestamp.month,
									  "week": timestamp.isocalendar()[1],
									  "day": timestamp.day,
									  "hour": timestamp.hour}}
		
		if memory_id is None:
			self._current_memory_id += 1

		return memory_vector
	
	##########################################################################################
	# Takes in a query, reformats it in a way to produce good results
	#   - query: statement or question
	#   - subject: subject of statement or question
	#   - returns a list of responses and their correspopnding similarity scores
	##########################################################################################
	async def query_fact(self, query:str, top_k=3):
		if ":" in query: # Remove any speaker prefixes, otherwise it'll ruin similarity scores
			query = query.split(":", 1)[1].strip()

		embedding = await self._text_analysis.embed(query, "query")
		response = await self.query(embedding.tolist(), self.facts_namespace, top_k=top_k)
		
		self._logger.debug(f"Query fact: {query}")

		facts = []
		for match in response["matches"]:
			fact = {"text": match["metadata"]["text"], 
					"score": match["score"], 
					"categories": match["metadata"]["categories"]}

			if "addendum" in match["metadata"]:
				fact["text"] += " " + match["metadata"]["addendum"]
			facts.append(fact)

		return facts

	##########################################################################################
	# Takes in a query, reformats it in a way to produce good results
	#   - query: statement or question
	#   - subject: subject of statement or question
	#   - returns a list of responses and their correspopnding similarity scores
	##########################################################################################
	async def query_memory(self, query:str, top_k=3):
		if ":" in query:
			query = query.split(":", 1)[1].strip()

		async with asyncio.TaskGroup() as tg:
			filters_task = tg.create_task(self._get_memory_filters(query))
			embedding_task = tg.create_task(self._text_analysis.embed(query, "query"))
		
		filters = await filters_task
		embedding = await embedding_task 

		response = await self.query(embedding.tolist(), 
							  		self.memories_namespace, 
									top_k=top_k, 
									filter=filters)

		self._logger.debug(f"Query memory: {query}, filters: {filters}")

			# If we're specifically asking for a memory, we should give it a boost
		similarity_score_offset = 0.0
		if "remember" in query.lower():
			similarity_score_offset += 0.5

		memories = []
		for match in response["matches"]:
			memory = {"text": match["metadata"]["text"], 
					  "score": match["score"] + similarity_score_offset, 
					  "timestamp_iso": match["metadata"]["timestamp_iso"]}
		
			memories.append(memory)

		return memories
	
	##########################################################################################
	# Takes in a query, makes a filter for the memory database based on the inferred time
	##########################################################################################
	async def _get_memory_filters(self, query:str):
		pinecone_filter = {}

		date_phrase = await self._text_analysis.extract_date_phrase(query)
		if date_phrase is None:
			return pinecone_filter

		async with asyncio.TaskGroup() as tg:
			datetime_task = tg.create_task(self._text_analysis.infer_date(date_phrase))
			granularity_task = tg.create_task(self._text_analysis.infer_date_granularity(date_phrase))

		datetime = await datetime_task
		granularity = await granularity_task

		self._logger.debug(f"Query: {query}, datetime: {datetime}, granularity: {granularity}")

		if datetime is not None:
			if granularity == "hour": 
				pinecone_filter["year"] = {"$eq": datetime.year}
				pinecone_filter["month"] = {"$eq": datetime.month}
				pinecone_filter["week"] = {"$eq": datetime.isocalendar()[1]}
				pinecone_filter["day"] = {"$eq": datetime.day}
				pinecone_filter["hour"] = {"$eq": datetime.hour}

			elif granularity == "day":
				pinecone_filter["year"] = {"$eq": datetime.year}
				pinecone_filter["month"] = {"$eq": datetime.month}
				pinecone_filter["week"] = {"$eq": datetime.isocalendar()[1]}
				pinecone_filter["day"] = {"$eq": datetime.day}

			elif granularity == "week":
				pinecone_filter["year"] = {"$eq": datetime.year}
				pinecone_filter["month"] = {"$eq": datetime.month}
				pinecone_filter["week"] = {"$eq": datetime.isocalendar()[1]}

			elif granularity == "month":
				pinecone_filter["year"] = {"$eq": datetime.year}
				pinecone_filter["month"] = {"$eq": datetime.month}

			elif granularity == "year":
				pinecone_filter["year"] = {"$eq": datetime.year}
	
		return pinecone_filter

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
async def test_memory_filters(vector_db : VectorDatabase):
	queries = ["What did I do this year?",
			   "What did I do two years ago?",
			   "What did I do last year?",
			   "What did I do the year before last year?",
			   "What did I do the year before last?",
			   "What did I do in 2022?",
			   "What did I do this month?",
			   "What did I do last month?",
			   "What did I do the month before last month?",
			   "What did I do the month before last?",
			   "What did I do in February?",
			   "What did I do in June of last year?",
			   "What did I do last June?",
			   "What did I do in June two years ago?",
			   "What did I do this week?",
			   "What did I do last week?",
			   "What did I do the week before last week?",
			   "What did I do the week before last?",
			   "What did I do five weeks ago?",
			   "What did I do today?",
			   "What did I do yesterday?",
			   "What did I do the day before yesterday?",
			   "What did I do on Tuesday?",
			   "What did I do on Wednesday?",
			   "What did I do on Tuesday of last week?",
			   "What did I do on Tuesday of this week?",
			   "What did I do this week Tuesday?",
			   "What did I do last week Tuesday?",
			   "What did I do last Tuesday?",
			   "What did I do on Tuesday two weeks ago?",
			   "It was on Tuesday, like, two weeks ago.",
			   "What did I do on February 20th?",
			   "What did I do on February 20th, 2025?",
			   "What did I do tonight?"
			   "What did I do this morning?",
			   "What did I do this afternoon?",
			   "What did I do this evening?",
			   "What did I do half an hour ago?",
			   "What did I do a couple hours ago?",
			   "What did I do on February 20th, 2025 at 2:21pm?"
			   ]

	for query in queries:
		filters = await helpers.time_function(vector_db._get_memory_filters, vector_db._logger, query)
		print(f"[Query]: {query}")
		print(f"[Filters]: {filters}")
		print()

##########################################################################################
async def test_fact_queries(vector_db: VectorDatabase):
	queries = ["When was Yuto born?",
				"When was Yuto-kun born?"]

	for query in queries:
		responses = await vector_db.query_fact(query)
		
		print(f"[Query]: {query}")
		for response in responses:
			print(f"{response['text']} (score: {response['score']})")

##########################################################################################
async def test_memory_queries(vector_db: VectorDatabase):
	queries = ["Do you remember what happened yesterday?"]

	for query in queries:
		memories = await vector_db.query_memory(query)
		
		print(f"[Query]: {query}")
		for memory in memories:
			print(f"{memory['text']} (score: {memory['score']})")

##########################################################################################
async def main():
	vector_db = VectorDatabase()
	try:
		await vector_db.start()
		await test_memory_filters(vector_db)

	finally:
		await vector_db.stop()

if __name__ == "__main__":
	asyncio.run(main())