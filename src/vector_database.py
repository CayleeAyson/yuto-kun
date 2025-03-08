import os
import asyncio

from text_analysis import TextAnalysis

from pinecone import PineconeAsyncio

import helpers
import yuto_facts

import datetime
from datetime import datetime, timezone, timedelta, date

import uuid

import torch
from torch import Tensor

VECTOR_DIMENSIONS = 1024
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
	async def query(self, embedding:Tensor=torch.empty(VECTOR_DIMENSIONS), namespace:str=None, filter={}, include_metadata=True, top_k=3):
		response = await self._index.query(vector=embedding.tolist(), 
										   namespace=namespace,
										   include_metadata=include_metadata, 
										   top_k=top_k,
										   filter=filter)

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

		fact_vector = {"id": f"{fact_data['id']}", 
					   "values": embedding.tolist(),
					   "metadata": metadata}
		
		return fact_vector

	##########################################################################################
	# Creates a memory
	#  - Returns a formated vector to be upserted
	##########################################################################################
	async def create_memory(self, memory_text:str, memory_type:str, timestamp:datetime, noteworthiness:int, memory_id=None):
		if memory_id is not None:
			memory_id_to_use = memory_id

		memory_text = memory_text.replace('\n', ' ').strip()

		guid = uuid.uuid4()
		memory_id_to_use = guid.int

		self._logger.info(f"Creating memory: {memory_id_to_use}")

		embedding = await self._text_analysis.embed(memory_text)
		memory_vector = {"id": f"memory_{memory_id_to_use}",
						 "values": embedding.tolist(),
						 "metadata": {"text": memory_text, 
									  "timestamp_iso": timestamp.isoformat() + 'Z',
									  "memory_type": memory_type,
									  "year": timestamp.year,
									  "month": timestamp.month,
									  "week": timestamp.isocalendar()[1],
									  "day": timestamp.day,
									  "hour": timestamp.hour,
									  "noteworthiness": noteworthiness
									  }
									}

		self._logger.info(f"Created memory: {memory_text}")

		return memory_vector
	
	async def create_or_update_profile(self):
		pass

	async def create_day_memory(self):
		pass

	##########################################################################################
	# Takes in a query, reformats it in a way to produce good results
	#   - query: statement or question
	#   - subject: subject of statement or question
	#   - returns a list of responses and their correspopnding similarity scores
	##########################################################################################
	async def query_fact(self, query:str, top_k=5):
		timer = helpers.get_timer()
		
		if ":" in query: # Remove any speaker prefixes, otherwise it'll ruin similarity scores
			query = query.split(":", 1)[1].strip()

		self._logger.debug(f"Query facts with: {query}")

			# TODO: WE EMBED MULTIPLE TIMES FOR THE SAME QUERY! FIX THIS!
		embedding = await self._text_analysis.embed(query, "query")
		response = await self.query(embedding, self.facts_namespace, top_k=top_k)

		facts = []
		for match in response["matches"]:
			fact = {"text": match["metadata"]["text"], 
					"score": match["score"], 
					"categories": match["metadata"]["categories"]}

			if "addendum" in match["metadata"]:
				fact["text"] += " " + match["metadata"]["addendum"]
			facts.append(fact)

		self._logger.debug(f"Retrieved Facts:")
		for fact in facts:
			self._logger.debug(f"Fact: {fact['text']}\nScore: {fact['score']})")
			fact["text"] = fact["text"].replace('\n', ' ').strip()

		self._logger.debug(f"Query facts took: {timer.get_time_elapsed()}")
		return facts

	##########################################################################################
	# Takes in a query, reformats it in a way to produce good results
	#   - query: statement or question
	#   - subject: subject of statement or question
	#   - returns a list of responses and their correspopnding similarity scores
	# A memory is a dictionary with the following keys:
	#   - text: The memory text
	#   - score: The similarity score of the memory
	#   - timestamp_iso: The timestamp of the memory in ISO format
	# TODO: Things like "six minutes" are being recognized as time phrases. Fix this.
	##########################################################################################
	async def query_memory(self, query:str, top_k=3):
		timer = helpers.get_timer()

		if ":" in query:
			query = query.split(":", 1)[1].strip()

		self._logger.debug(f"Query memories with: {query}")

		async with asyncio.TaskGroup() as tg:
			infer_task = tg.create_task(self._text_analysis.infer_datetime(query))
			embedding_task = tg.create_task(self._text_analysis.embed(query, "query"))
			date_phrase_task = tg.create_task(self._text_analysis.extract_date_phrase(query))
		
		target_datetime, activated_parts = await infer_task

		filters = self._get_memory_filters(target_datetime, activated_parts)
		self._logger.debug(f"Filters: {filters}")
		
		embedding = await embedding_task
		response = await self.query(embedding, 
							  		self.memories_namespace, 
									top_k=50, 
									filter=filters)

		date_phrase = await date_phrase_task

			# Create a list of memories
		memories = []
		if date_phrase is None: # If we're not talking about a specific time, we use a recency bias
			for match in response["matches"]:
				memory = {"text": match["metadata"]["text"], 
						  "score": match["score"], 
						  "timestamp_iso": match["metadata"]["timestamp_iso"]}

				memory = self._add_recency_bias(memory)
				memories.append(memory)
		else:
			for match in response["matches"]:
				memory_text = match["metadata"]["text"]
				memory_text = date_phrase + ", " + match["metadata"]["text"] # Add the date phrase to the memory text, so Yuto-kun knows what time we're talking about

				memory = {"text": memory_text, 
						  "score": match["score"] + 0.6, # Add a bias to the score, since we're talking about a specific time 
						  "timestamp_iso": match["metadata"]["timestamp_iso"]}

				memories.append(memory)

			# Sort memories by score in descending order and return only top_k
		memories.sort(key=lambda memory: memory["score"], reverse=True)
		memories_to_return =  memories[:top_k]
		
		self._logger.debug(f"Retrieved Memories:")
		for memory in memories_to_return:
			self._logger.debug(f"Memory: {memory['text']}\nScore: {memory['score']})")
			memory["text"] = memory["text"].replace('\n', ' ').strip()

		self._logger.debug(f"Query memories took: {timer.get_time_elapsed()}")
		return memories_to_return
	
	##########################################################################################
	# Modifies similarity scores based on the recency of the memory
	##########################################################################################
	def _add_recency_bias(self, memory):
		timestamp = datetime.fromisoformat(memory["timestamp_iso"].replace('Z', '')) # Why the fuck did the LLM recommend putting a Z if I just gotta take it out anyway? x.x
		timestamp = timestamp.replace(tzinfo=timezone.utc)
		time_diff = helpers.get_timestamp() - timestamp

		if time_diff.days == 0:
			memory["score"] += 0.3
		elif time_diff.days == 1:
			memory["score"] += 0.2
		elif time_diff.days >= 90:
			memory["score"] -= 0.3
		elif time_diff.days >= 30:
			memory["score"] -= 0.2
		elif time_diff.days >= 14:
			memory["score"] -= 0.1
		elif time_diff.days >= 7:
			memory["score"] += 0.0
		else:  # For days 2-6
			memory["score"] += 0.1

		return memory

	##########################################################################################
	# Retrieves the last memory. Used to remind Yuto-kunw what happened last and how long ago
	##########################################################################################
	async def retrieve_last_memory(self):
		self._logger.info("Retrieving last memory...")

			# Start with checking today's memories
		now = datetime.now(timezone.utc)
		memory_filter = self._get_memory_filters(now, {"YEAR", "MONTH", "WEEK", "DAY"})

		possible_memories = {"matches": []}
		while len(possible_memories["matches"]) == 0:
			possible_memories = await self.query(namespace=self.memories_namespace, filter=memory_filter, top_k=200)
			
				# If no memories found, go back a day
			if len(possible_memories["matches"]) == 0:
				now -= timedelta(days=1)
				memory_filter = self._get_memory_filters(now, {"YEAR", "MONTH", "WEEK", "DAY"})

		latest_memory = None
		latest_timestamp = None

			# Find last memory by timestamp
		for match in possible_memories["matches"]:
			timestamp_str = match["metadata"]["timestamp_iso"]
			timestamp = datetime.fromisoformat(timestamp_str.replace('+00:00Z', ''))
			
			if latest_timestamp is None or timestamp > latest_timestamp:
				latest_timestamp = timestamp
				latest_memory = match

		if latest_memory:
			self._logger.info(f"Retrieved last memory: {latest_memory['metadata']['text']}")
			latest_memory["metadata"]["text"] = latest_memory["metadata"]["text"].replace('\n', ' ').strip()
			return latest_memory['metadata']
		else:
			self._logger.error("No last memory found")
			return None
			
	##########################################################################################
	# Makes a filter for the memory database based on the inferred time
	##########################################################################################
	def _get_memory_filters(self, target_datetime:datetime, activated_parts:set):
		pinecone_filter = {}

		self._logger.debug(f"target_datetime: {target_datetime}, activated_parts: {activated_parts}")

		if target_datetime is not None:
			if "YEAR" in activated_parts:
				pinecone_filter["year"] = {"$eq": target_datetime.year}
			if "MONTH" in activated_parts:
				pinecone_filter["month"] = {"$eq": target_datetime.month}
			if "WEEK" in activated_parts:
				pinecone_filter["week"] = {"$eq": target_datetime.isocalendar()[1]}
			if "DAY" in activated_parts:
				pinecone_filter["day"] = {"$eq": target_datetime.day}
			if "HOUR" in activated_parts:
				pinecone_filter["hour"] = {"$eq": target_datetime.hour}
	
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
	# Upserts the entire fact dataset
	##########################################################################################
	async def summarize_memories(self):
		self._logger.info("Summarizing memories...")

		today = datetime.now(timezone.utc)

##########################################################################################
# Test functions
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
	queries = ["What did I do this year?",
			   "What did I do on Thursday?",
			   "What did I do last year?",
			   "What did I do half an hour ago?",
			   "What did I do a couple hours ago?",
			   "What did I do on February 20th, 2025?"
			   ]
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
		memories = await vector_db.query_memory("What did I do on February 20th, 2025?")
		print(memories)
		memories = await vector_db.query_memory("How are you doing, Yuto-kun?")
		for memory in memories:
			print(memory)
	finally:
		await vector_db.stop()

if __name__ == "__main__":
	asyncio.run(main())