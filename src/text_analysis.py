import os
import spacy
import asyncio
import helpers

from pinecone import PineconeAsyncio
from sentence_transformers import SentenceTransformer

import yuto_facts
import re
import logging


##########################################################################################
# Reforms the sentence by replacing pronouns with the subject
##########################################################################################
def reform_sentence_on_subject(sentence, subject):
	reformed_sentence = sentence

	reformed_sentence = re.sub(r"\bhave\b", "has", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bwere\b", "was", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bweren't\b", "wasn't", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bare\b", "is", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\baren't\b", "isn't", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bdo\b", "does", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bdon't\b", "doesn't", reformed_sentence, flags=re.IGNORECASE)

	reformed_sentence = re.sub(r"\byour\b", f"{subject}'s", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\byou\b", f"{subject}", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bshe\b", f"{subject}", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bhe\b", f"{subject}", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bher\b", f"{subject}'s", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bhis\b", f"{subject}'s", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bit\b", f"{subject}", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bits\b", f"{subject}'s", reformed_sentence, flags=re.IGNORECASE)
	reformed_sentence = re.sub(r"\bit's\b", f"{subject} is", reformed_sentence, flags=re.IGNORECASE)

	return reformed_sentence

##########################################################################################
# VectorEmbedding
##########################################################################################
class VectorEmbedding:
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

		self._logger = helpers.init_logger(__name__, self.__class__.__name__, logging.INFO)

	##########################################################################################
	# Initializes
	##########################################################################################
	async def start(self):
		self._logger.info("* Starting VectorEmbedding *")
		
		try:
			if self._model is None:
				self._model = await asyncio.to_thread(SentenceTransformer, 
										  			  self._model_name, 
													  prompts={"query": "query: ", "document": "passage: "},
													  default_prompt_name="document")
				self._logger.info(f"Loaded model: {self._model_name}")
		except Exception as e:
			self._logger.error(f"Error loading model: {e}")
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
	async def stop(self):
		await self._index.close()
		await self._pinecone.close()

		self._logger.info("* Stopping VectorEmbedding *")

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
		reformed_query = reform_sentence_on_subject(query, subject)

		embedding = await self.embed(reformed_query, "query")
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
# Uses various methods, primarilytextcat models to classify the intent of text
##########################################################################################
class TextCategorizer:
	def __init__(self):
		self._nlp = None

		self._enterstate_model = None
		self._response_worth_model = None
		self._command_model = None

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	##########################################################################################
	# Initializes
	##########################################################################################
	async def start(self):
		self._logger.info("* Starting TextCategorizer *")
		
		if "en_core_web_sm" in spacy.util.get_installed_models():
			self._nlp = await asyncio.to_thread(spacy.load, "en_core_web_sm")
			self._logger.info("Loaded 'en_core_web_sm' model.")
		else:
			self._logger.critical("Missing SpaCy Model!")
			exit(-1)

		self._logger.info("Loading TextCatagorizer Models")
		ENTERSTATE_MODEL_FILEPATH = "./models/textcat_enterstate/"
		RESPONSE_WORTH_MODEL_FILEPATH = "./models/textcat_response_worth/"
		COMMAND_MODEL_FILEPATH = "./models/textcat_command/"

		try:
			async with asyncio.TaskGroup() as tg:
				load_enterstate_task = tg.create_task(asyncio.to_thread(spacy.load, ENTERSTATE_MODEL_FILEPATH))
				load_response_task = tg.create_task(asyncio.to_thread(spacy.load, RESPONSE_WORTH_MODEL_FILEPATH))
				load_command_task = tg.create_task(asyncio.to_thread(spacy.load, COMMAND_MODEL_FILEPATH))

		except ExceptionGroup as e:
			self._logger.error(f"Error loading textcat models: {e}")

		self._enterstate_model = load_enterstate_task.result()
		self._response_worth_model = load_response_task.result()
		self._command_model = load_command_task.result()

		self._logger.info("Loaded TextCatagorizer Models")
		self._logger.info("*** Started TextCategorizer ***")

	##########################################################################################
	# Uninitializes
	##########################################################################################
	async def stop(self):
		self._logger.info("* Stopping TextCategorizer *")

	##########################################################################################
	# Runs the TextClassifer on a piece of text using an input trained model
	#  - model_name: name of the model (enterstate, response_worth, command)
	#  - text: the text to classify
	#  returns label, confidence level
	##########################################################################################
	async def textcat(self, model_name: str, text: str):
		if model_name == "enterstate":
			self._logger.debug("Running enterstate text categorizer...")
			model = self._enterstate_model
			
		elif model_name == "response_worth":
			model = self._response_worth_model
			self._logger.debug("Running response_worth text categorizer...")

		elif model_name == "command":
			model = self._command_model
			self._logger.debug("Running command text categorizer...")
			
		else:
			self._logger.error(f"Invalid Model: {model_name}")
			return None

		text = text.strip()
		doc = model(text)

		# Return None intent and 0.0 confidence if no textcat component
		if "textcat" not in model.pipe_names:
			self._logger.error(f"textcat component not found in model: {model_name}. Pipeline components: {model.pipe_names}")
			return None, 0.0

		# Return None intent and 0.0 confidence if no categories are found
		categories = doc.cats 
		if not categories:
			self._logger.error(f"No categories found in model: {model_name}")
			return None, 0.0

		# Get the intent with the highest probability, and its confidence level
		category = max(categories, key=categories.get) 
		confidence = categories[category]

		return category, confidence
	
##########################################################################################
# Main
##########################################################################################
async def test_queries(vector_embedding: VectorEmbedding):
	queries = ["When were you born?",
			   "What's your name?",
			   "What's your favorite color?",
			   "What's Twilli's favorite color?",
			   "When were you created?",
			   "Who created you?",
			   "What do you like doing?",
			   "Who are you?",
			   "What time is it?",
			   "Are you guys gonna play Minecraft?",
			   "How long have you been working on Yuto?"]
	
	for query in queries:
		responses = await vector_embedding.query_fact(query, "Yuto-kun")
		print(f"{query}: {responses[0]['fact']} (score: {responses[0]['score']})")


async def main():
	vector_embedding = VectorEmbedding()

	try:
		await vector_embedding.start()
	#await vector_embedding.upsert_all_facts()
		await test_queries(vector_embedding)
	finally:
		await vector_embedding.stop()

if __name__ == "__main__":
	asyncio.run(main())