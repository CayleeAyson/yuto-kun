import spacy
import asyncio
import helpers
import re

from fastcoref import LingMessCoref
from sentence_transformers import SentenceTransformer
import spacy
import logging

import dateparser
from datetime import datetime, timezone, timedelta
from dateutil.relativedelta import relativedelta

from torch import Tensor
from datasets.utils.logging import disable_progress_bar
disable_progress_bar()

NAMES_OF_DAYS =  ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NAMES_OF_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
				   "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

NAMES_OF_DATETIME_TYPES = ["DATE", "TIME", "DATE_TIME", 
						   "RELATIVE_DAY", "RELATIVE_WEEK", "RELATIVE_MONTH", "RELATIVE_YEAR", "RELATIVE_DATE", "RELATIVE_TIME",
						   "YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "TIME_OF_DAY", 
						   "CLOSE_RELATIVE_WEEK", "CLOSE_RELATIVE_MONTH", "CLOSE_RELATIVE_DAY"]

NAMES_OF_RELATIVE_DATETIME_TYPES = ["CLOSE_RELATIVE_DAY", "CLOSE_RELATIVE_WEEK", "CLOSE_RELATIVE_MONTH", 
									"RELATIVE_DAY", "RELATIVE_WEEK", "RELATIVE_MONTH", "RELATIVE_YEAR", "RELATIVE_DATE", "RELATIVE_TIME"]
NAMES_OF_STATIC_DATETIME_TYPES = ["YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "TIME_OF_DAY"]

##########################################################################################
# Analyizes and modifies text
##########################################################################################
class TextAnalysis:
	_instance = None
	_logger = helpers.init_logger(__name__, "TextAnalysis")

	def __new__(cls, *args, **kwargs):
		if cls._instance is None:
			cls._instance = super().__new__(cls)
		return cls._instance

	def __init__(self, embedding_model_name='Snowflake/snowflake-arctic-embed-l-v2.0'):
		if getattr(self, '_initialized', False): # <--- Prevents re-init
			return

		self._started = False

		self._nlp = None
		self._nlp_datetime = None
		self._fcoref = None

		self._embedding_model = None
		self._embedding_model_name = embedding_model_name

			# Disable debug and info logging from libraries
		logging.getLogger("spacy").setLevel(logging.WARNING)
		logging.getLogger("fastcoref").setLevel(logging.WARNING)

	##########################################################################################
	# Initializes
	##########################################################################################
	@helpers.log_start
	async def start(self, load_spacy=True,
						  load_embedding=True,
						  load_coref=True):
		if self._started is True:
			self._logger.warning("TextAnalysis already started.")
			return
		
		self._started = True

		if load_spacy is True:
			self._nlp = await asyncio.to_thread(spacy.load, "en_core_web_sm")

				# All of this to help recognize Yuto-kun as a single token, entity, thing
				# And to separate the contractions from them
			self._nlp.tokenizer.add_special_case("Yuto-kun", [{"ORTH": "Yuto-kun"}]) # Make yuto-kun a single token
			self._nlp.tokenizer.add_special_case("Yuto-kun's", [{"ORTH": "Yuto-kun"}, {"ORTH": "'s"}])
			self._nlp.tokenizer.add_special_case("Yuto-kun'm", [{"ORTH": "Yuto-kun"}, {"ORTH": "'m"}])
			self._nlp.tokenizer.add_special_case("Yuto-kun're", [{"ORTH": "Yuto-kun"}, {"ORTH": "'re"}])
			self._nlp.tokenizer.add_special_case("yuto-kun", [{"ORTH": "yuto-kun"}])

			self._nlp.tokenizer.add_special_case("Twilli", [{"ORTH": "Twilli"}])
			self._nlp.tokenizer.add_special_case("Twilli's", [{"ORTH": "Twilli"}, {"ORTH": "'s"}])
			self._nlp.tokenizer.add_special_case("Twilli'm", [{"ORTH": "Twilli"}, {"ORTH": "'m"}])
			self._nlp.tokenizer.add_special_case("Twilli're", [{"ORTH": "Twilli"}, {"ORTH": "'re"}])

			self._nlp.tokenizer.add_special_case("'m", [{"ORTH": "'m"}])
			self._nlp.tokenizer.add_special_case("'re", [{"ORTH": "'re"}])
			self._nlp.tokenizer.add_special_case("'s", [{"ORTH": "'s"}])

			self._logger.info("Loaded main nlp model: 'en_core_web_sm' model.")

				# Add entity ruler to recognize relative time and day of week
				# Used to infer dates from sentences
			self._nlp_datetime = spacy.load("en_core_web_sm", exclude=["tagger", "parser", "tok2vec", "lemmatizer", "attribute_ruler"])
			ruler = self._nlp_datetime.add_pipe("entity_ruler", config={"overwrite_ents": True}, after="ner")
			patterns = [
				{"label": "YEAR", "pattern": [{"TEXT": {"REGEX": r"^\d{4}$"}}]},
				
				{"label": "MONTH", "pattern": [{"LOWER": {"IN": NAMES_OF_MONTHS}}]},

				{"label": "DAY_OF_MONTH", "pattern": [{"TEXT": {"REGEX": r"^(0?[1-9]|[12][0-9]|3[01])(st|nd|rd|th)?$"}}]},
				{"label": "DAY_OF_WEEK", "pattern": [{"LOWER": {"IN": NAMES_OF_DAYS}}]},

				{"label": "CLOSE_RELATIVE_DAY", "pattern": [{"LOWER": {"IN": ["yesterday", "today", "tomorrow"]}}]},

				{"label": "CLOSE_RELATIVE_WEEK", "pattern": [{"LOWER": {"IN": ["next", "this", "last"]}},
															 {"LOWER": {"IN": NAMES_OF_DAYS}}]},
														
				{"label": "CLOSE_RELATIVE_MONTH", "pattern": [{"LOWER": {"IN": ["next", "this", "last"]}},
															  {"LOWER": {"IN": NAMES_OF_MONTHS}}]},
				
				{"label": "RELATIVE_DAY", "pattern": [{"LIKE_NUM": True}, {"LOWER": "days"}, {"LOWER": "ago"}]},
				{"label": "RELATIVE_WEEK", "pattern": [{"LIKE_NUM": True}, {"LOWER": "weeks"}, {"LOWER": "ago"}]},
				{"label": "RELATIVE_MONTH", "pattern": [{"LIKE_NUM": True}, {"LOWER": "months"}, {"LOWER": "ago"}]},
				{"label": "RELATIVE_YEAR", "pattern": [{"LIKE_NUM": True}, {"LOWER": "years"}, {"LOWER": "ago"}]},

				{"label": "RELATIVE_DATE", "pattern": [{"LOWER": {"IN": ["next", "this", "last"]}}, {"LOWER": {"IN": ["week", "month", "year"]}}]},

				{"label": "TIME_OF_DAY", "pattern": [{"LOWER": {"IN": ["morning", "afternoon", "evening", "night"]}}]},
				
			]

			ruler.add_patterns(patterns)
			self._logger.info("Loaded datetime nlp model.")

		if load_embedding is True:
			try:
				self._embedding_model = await asyncio.to_thread(SentenceTransformer,
																self._embedding_model_name,
																prompts={"query": "query: ", "document": "passage: "},
																default_prompt_name="document")

				self._logger.info(f"Loaded vector embedding model: {self._embedding_model_name}")
			except Exception as e:
				self._logger.error(f"Error loading vector embedding model: {e}")
				raise

		if load_coref is True:
			self._fcoref = await asyncio.to_thread(LingMessCoref, device='cuda:0', enable_progress_bar=False)
			self._logger.info("Loaded fastcoref.")

	##########################################################################################
	# Uninitializes
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		self._nlp = None
		self._embedding_model = None
		self._nlp_coref = None

		self._started = False

	##########################################################################################
	# Embed text to a vector
	##########################################################################################
	async def embed(self, text:str, prompt_name="document") -> Tensor:
		if self._started is False:
			self._logger.error("TextAnalysis not started!")
			return

		timer = helpers.get_timer()
		response = await asyncio.to_thread(self._embedding_model.encode,
							   		 	   sentences=text,
									 	   prompt_name=prompt_name,
										   show_progress_bar=False,
										   convert_to_numpy=False)

		self._logger.debug(f"Embedded text: {text}. Took {timer.get_time_elapsed()} seconds.")
		return response
	
	def _run_nlp_in_thread(self, nlp, text, timer_id):
		inner_nlp_timer = helpers.get_timer() # Timer inside the thread function
		self._logger.debug(f"[{timer_id}] _run_nlp_in_thread - Starting nlp_pipeline(text)") # Log start inside thread
		doc = nlp(text) # <---- Run nlp_pipeline *inside* the thread
		elapsed_time = inner_nlp_timer.get_time_elapsed()
		self._logger.debug(f"[{timer_id}] _run_nlp_in_thread - Finished nlp_pipeline(text) - Time inside nlp_pipeline: {elapsed_time:.4f} seconds") # Log end and duration inside thread
		return doc
	
	##########################################################################################
	# Replaces pronouns with their respective nouns
	# Sentence is a chat message, usually prefixed with a speaker
	# TODO: Add coreferencing multi-word nouns, it'll help with retrieval
	##########################################################################################
	async def resolve_corefs(self, context:list[str], sentence, detailed_debug=False):
		if self._started is False:
			self._logger.error("TextAnalysis not started!")
			return

		function_timer = helpers.get_timer()
		self._logger.debug(f"{function_timer.get_id()}] Resolving corefs for sentence: {sentence}")

			# If the pronoun is first person, replace with the speaker
			# This helps future coreference resolutions too
		if ':' in sentence:
			speaker = sentence.split(":", 1)[0]
			
			pattern = re.compile(r"\b(I|I'm|me|myself)\b", re.IGNORECASE)
			sentence = pattern.sub(speaker, sentence)

		full_text = "\n".join(context + [sentence])

		self._logger.debug(f"[{function_timer.get_id()}] resolve_corefs - Full text: {full_text}")

			# Get clusters
		nlp_timer = helpers.get_timer()
		try:
			doc = await asyncio.to_thread(self._run_nlp_in_thread, self._nlp, full_text, function_timer.get_id())
			self._logger.debug(f"[{function_timer.get_id()}] resolve_corefs - After asyncio.to_thread(self._nlp) - Time in self._nlp: {nlp_timer.get_time_elapsed()} seconds.")
		except Exception as e:
			self._logger.error(f"[{function_timer.get_id()}] resolve_corefs - ERROR in asyncio.to_thread(self._nlp): {e}")
			return		
		
			# Predict corefs
		fcoref_timer = helpers.get_timer()
		self._logger.debug(f"[{function_timer.get_id()}] resolve_corefs - Before self._fcoref.predict")
		try:
			prediction = self._fcoref.predict([token.text for token in doc], is_split_into_words=True)
			self._logger.debug(f"[{function_timer.get_id()}] resolve_corefs - After self._fcoref.predict - Time in self._fcoref.predict: {fcoref_timer.get_time_elapsed()} seconds.")
		except Exception as e:
			self._logger.error(f"[{function_timer.get_id()}] resolve_corefs - ERROR in self._fcoref.predict: {e}")
			return 

		clusters = prediction.get_clusters(as_strings=False)
		clusters_indices = []
		
		if detailed_debug is True:
			self._logger.debug(f"Tokens: {[token.text for token in doc]}")
			self._logger.debug(f"Clusters: {clusters}")
		
			# Find token index of each cluster
		for cluster in clusters:
			cluster_indices = []
			for left_idx, right_idx, in cluster:
				if right_idx - left_idx == 1:  # TODO: Right now, we're only considering nouns that are only one woord
					span = doc[left_idx:right_idx]
					cluster_indices.append(span.start)

			clusters_indices.append(cluster_indices)

		if detailed_debug is True:
			self._logger.debug(f"Tokens: {[token.text for token in doc]}")
			self._logger.debug(f"Clusters: {clusters}")
			self._logger.debug(f"Cluster indices: {clusters_indices}")
			self._logger.debug(f"Cluster words: {[[doc[index].text for index in cluster_indices] for cluster_indices in clusters_indices]}")

		resolved_indices = []

			# Loop through indices in each cluster, if there's a noun, record the index
			# Otherwise, put -1 so we know there was no noun in the cluster
		for cluster_indices in clusters_indices:
			noun_index = None 
			for index in cluster_indices: # It doesn't recognize yuto-kun as a proper noun sometimes
				if doc[index].pos_ in ["NOUN", "PROPN"] or doc[index].text.lower() in ["yuto-kun"]:
					noun_index = index
					break

			if noun_index is None:
				resolved_indices.append(-1)
			else:
				resolved_indices.append(noun_index)
				if detailed_debug is True:
					self._logger.debug(f"Found noun '{doc[noun_index].text}' at index {noun_index}")
		
		if detailed_debug is True:
			self._logger.debug(f"Resolved cluster indices: {resolved_indices}")

			# Resolve tokens
		token_text_list = [token.text for token in doc]

			# Go through each cluster
		for idx, cluster_indices in enumerate(clusters_indices):
			if resolved_indices[idx] == -1:
				continue

				# Change each word in the cluster to the cluster's noun
			resolved_index = resolved_indices[idx]
			for index in cluster_indices:

					# Resolve token. Add an 's if it's possessive
				if doc[index].text.lower() in ["mine", "yours", "his", "hers", "its", "ours", "theirs", "your"]:
					token_text_list[index] = doc[resolved_index].text + "'s"
				else:
					token_text_list[index] = doc[resolved_index].text
				
				if detailed_debug is True:
					self._logger.debug(f"Changed token '{doc[index].text}' to '{token_text_list[index]}'")
		
		if detailed_debug is True:
			self._logger.debug(f"Resolved tokens: {token_text_list}")

			# Get the subset of tokens after the last newline ("\n")
		last_newline_index = len(token_text_list) - 1 - token_text_list[::-1].index("\n")
		last_sentence_token_list = token_text_list[last_newline_index + 1:] if last_newline_index != -1 else token_text_list

			# Save the prefix and remove if for conjugation. It helps it
		colon_index = next((i for i, token in enumerate(last_sentence_token_list) if ':' in token), None)
		if colon_index is not None:
			speaker = " ".join(last_sentence_token_list[:colon_index])
			speaker = re.sub(r'\s*-\s*', '-', speaker) # Remove whitespace inbetween '-'
			last_sentence = " ".join(last_sentence_token_list[colon_index+1:])
		else:
			speaker = None
			last_sentence = " ".join(last_sentence_token_list)

		conjugated_sentence = await self.conjugate_verbs(last_sentence, detailed_debug)
		
			# Add the speaker back
		if speaker is not None:
			conjugated_sentence = f"{speaker}: {conjugated_sentence}"

		self._logger.debug(f"[ID: {function_timer.get_id()}] Resolved sentence: {conjugated_sentence}")
		self._logger.debug(f"[ID: {function_timer.get_id()}] Time taken to resolvfe corefs: {function_timer.get_time_elapsed()} seconds.")
		return conjugated_sentence

	##########################################################################################
	# Conjugates verbs
	##########################################################################################
	async def conjugate_verbs(self, sentence, detailed_debug=False):
		self._logger.debug(f"Conjugating sentence: {sentence}")

		function_timer = helpers.get_timer()
		self._logger.debug(f"[ID: {function_timer.get_id()}] Conjugating verbs for sentence: {sentence}")

		nlp_timer = helpers.get_timer()
		try:
			doc = await asyncio.to_thread(self._run_nlp_in_thread, self._nlp, sentence, function_timer.get_id())
			self._logger.debug(f"[{function_timer.get_id()}] conjugate verbs - After asyncio.to_thread(self._nlp) - Time in self._nlp: {nlp_timer.get_time_elapsed()} seconds.")
		except Exception as e:
			self._logger.error(f"[{function_timer.get_id()}] conjugate verbs - ERROR in asyncio.to_thread(self._nlp): {e}")
			return
		
		text_tokens = [token.text for token in doc]

		if detailed_debug is True:
			self._logger.debug(f"Tokens: {text_tokens}")
			self._logger.debug(f"POS: {[token.pos_ for token in doc]}")

		for token in doc:
			if token.pos_ in ("NOUN", "PROPN"): # If we've found a noun
				verb_token_to_conjugate = self._find_auxiliary_verb_recursive(token.head) # Find a verb to conjugate

					# Auxiliary verb found
				if verb_token_to_conjugate is not None: 
					verb_text = text_tokens[verb_token_to_conjugate.i]
					verb_index = verb_token_to_conjugate.i

						# These are the only auxiliary verbs that really change based on the subject.
						# Other ones such as, "can", "will", don't usually change based on the subject.
						# 	Example:  "Can you swim?" -> "Can Yuto-kun swim?" 
						# There are other verbs that we don't currently handle:
						# 	Example:  "You run fast." -> "Yuto-kun runs fast
					if verb_text.lower() in ["are", "'re"]:
						text_tokens[verb_index] = "is"
					elif verb_text.lower() in ["am", "'m"]:
						text_tokens[verb_index] = "is"
					elif verb_text.lower() == "were":
						text_tokens[verb_index] = "was"
					elif verb_text.lower() == "have":
						text_tokens[verb_index] = "has"
					elif verb_text.lower() == "do":
						text_tokens[verb_index] = "does"

					if detailed_debug is True:
						self._logger.debug(f"Auxiliary Verb={text_tokens[verb_index]}")
						self._logger.debug(f"Conjugated verb='{text_tokens[verb_index]}'") 

		reformed_sentence = " ".join(text_tokens)
		
			# Manually fixes spacing issues from tokenization
		reformed_sentence = re.sub(r"\s+(n't|'s|'re|!|,|\.|\?)", r"\1", reformed_sentence)
		reformed_sentence = re.sub(r'\s*-\s*', '-', reformed_sentence)

			# Capitlizes sentence
		reformed_sentence = reformed_sentence[0].upper() + reformed_sentence[1:]
		self._logger.debug(f"Conjugated sentence: {reformed_sentence}")
		self._logger.debug(f"Time taken to conjugate verbs: {function_timer.get_time_elapsed()} seconds.")
		return reformed_sentence

	# DFS to find auxiliary verbs
	##########################################################################################
	def _find_auxiliary_verb_recursive(self, token:spacy.tokens.Token):
		if token.pos_ == "AUX":
			return token

		for child in token.children:
			aux_verb = self._find_auxiliary_verb_recursive(child)
			if aux_verb:
				return aux_verb

		return None # No auxiliary verb found in this branch
	
	##########################################################################################
	# Infer the date from a sentence and extract it
	#   return: the date phrase
	##########################################################################################	
	async def extract_date_phrase(self, sentence:str) -> str:
		if self._started is False:
			self._logger.error("TextAnalysis not started!")

		doc = await asyncio.to_thread(self._nlp, sentence)
		date_entities = [ent.text for ent in doc.ents if ent.label_ in NAMES_OF_DATETIME_TYPES]
		
		if date_entities:
			date_phrase = " ".join(date_entities) # Combine extracted entities into a phrase (if multiple)
			self._logger.debug(f"NER Extracted Datetime Phrase: '{date_phrase}'") # Debugging output
			return date_phrase
		else:
			return None

	##########################################################################################
	# Infer the date from a phrase and extract it
	#   return: the datetime object of the date, and activated parts
	#           activated parts are the parts of the date that were activated
	##########################################################################################
	async def infer_datetime(self, sentence:str, detailed_debug=True) -> tuple[datetime, set[str]]:
		if self._started is False:
			self._logger.error("TextAnalysis not started!")
	
			# Grab all the date entities
		doc = await asyncio.to_thread(self._nlp_datetime, sentence)
		date_entities = [ent for ent in doc.ents if ent.label_ in NAMES_OF_DATETIME_TYPES]
		reference_time = datetime.now(timezone.utc)
	
		if len(date_entities) == 0:
			return None, {None}

		if len(date_entities) == 1:
			entity_label = date_entities[0].label_

			if entity_label in ["TIME_OF_DAY"]: # Does nothing right now
				target_date = reference_time.replace(hour=0, minute=0, second=0, microsecond=0)
				return target_date, {"DAY"}

			entity_text = date_entities[0].text.lower()
			
				# Parser cant handle these properly, so we do em manually
				# Last Tuesday, means "Last week tuesday"
			if entity_label in ["CLOSE_RELATIVE_WEEK"]:
				if "last" in entity_text:
					week_start = reference_time - relativedelta(weeks=1, weekday=0) # Monday of last week
				elif "next" in entity_text:
					week_start = reference_time + relativedelta(weeks=1, weekday=0)
				elif "this" in entity_text:
					week_start = reference_time.replace(weekday=0)
				
				day_of_week = next((day for day in NAMES_OF_DAYS if day in entity_text), None)
				target_day_index = NAMES_OF_DAYS.index(day_of_week)
				target_date = week_start + relativedelta(days=target_day_index)
				return target_date, {"YEAR", "MONTH", "WEEK", "DAY"}
			
				# Last June means "June of last year"
			elif entity_label in ["CLOSE_RELATIVE_MONTH"]:
				if "last" in entity_text:
					target_date = reference_time - relativedelta(years=1)
				elif "next" in entity_text:
					target_date = reference_time + relativedelta(years=1)
				else:
					target_date = reference_time

				month = next((month for month in NAMES_OF_MONTHS if month in entity_text), None)
				target_month_index = NAMES_OF_MONTHS.index(month) % 12 # Our list of months is repeated twice
				target_date = target_date.replace(month=target_month_index)

				return target_date, {"YEAR", "MONTH"}
			
			else:
				activated_parts = set()

					# If the date is just "January, or Tuesday", we only activate those parts
					# e.g. "January" could mean any january, so we don't activate the year
					# or "Every tuesday" could mean any tuesday, so we don't activate the month or year
				if entity_label in ["YEAR", "RELATIVE_YEAR"]:
					activated_parts = {"YEAR"}
				elif entity_label in ["MONTH"]:
					activated_parts = {"MONTH"}
				elif entity_label in ["DAY_OF_MONTH", "DAY_OF_WEEK"]:
					activated_parts = {"DAY"}

					# Relative time entities include their subparts
					# e.g. "1 weeks ago" means specifically 1 weeks ago, probably in the same month and year
				elif entity_label in ["RELATIVE_MONTH"]:
					activated_parts = {"YEAR", "MONTH"}
				elif entity_label in ["RELATIVE_WEEK"]:
					activated_parts = {"YEAR", "MONTH", "WEEK"}
				elif entity_label in ["RELATIVE_DAY", "CLOSE_RELATIVE_DAY"]:
					activated_parts = {"YEAR", "MONTH", "WEEK", "DAY"}

				elif entity_label == "RELATIVE_DATE":
					if "week" in entity_text:
						activated_parts = {"YEAR", "MONTH", "WEEK"}
					elif "month" in entity_text:
						activated_parts = {"YEAR", "MONTH"}
					elif "year" in entity_text:
						activated_parts.add("YEAR")

				parsed_date = dateparser.parse(date_entities[0].text, settings={'RELATIVE_BASE': reference_time})
				
				if parsed_date:
					return parsed_date, activated_parts
				else:
					return reference_time, {"YEAR", "MONTH", "WEEK", "DAY"} # By default, return today. Cause there's lots of "TIME" entities we don't handle

			# We have multiple date entities, gotta break them down
		elif len(date_entities) > 1: 
				# Check for duplicate label types. If there are duplicates, we can't infer the date
			labels = [ent.label_ for ent in date_entities]
			duplicates = {label for label in labels if labels.count(label) > 1}

			if duplicates:
				self._logger.warning(f"Duplicate entity labels found: {duplicates}. Unable to infer date.")
				return None, {None}

				# Debug
			if detailed_debug is True:
				self._logger.debug(f"Multiple entity labels found. Date Entities: {date_entities}")
				for ent in date_entities:
					self._logger.debug(f"Entity: {ent} - Label: {ent.label_}")

				# Handle relative time entities first
			activated_parts = set()
			target_date = reference_time
			for ent in date_entities:
				if ent.label_ in NAMES_OF_RELATIVE_DATETIME_TYPES:
					date_part, new_activated_parts = await self.infer_datetime(ent.text)
					activated_parts = activated_parts.union(new_activated_parts)

					if ent.label_ == "CLOSE_RELATIVE_DAY":
						target_date = date_part
					elif ent.label_ == "CLOSE_RELATIVE_WEEK": # This works because "last Monday" will never be used in a context where other relatives would afect it
						target_date = date_part
					elif ent.label_ == "CLOSE_RELATIVE_MONTH":
						target_date = date_part
					if ent.label_ == "RELATIVE_DAY":
						target_date = target_date + relativedelta(days=date_part.day - reference_time.day)
					elif ent.label_ == "RELATIVE_WEEK":
						target_date = target_date + relativedelta(weeks=date_part.isocalendar()[1] - reference_time.isocalendar()[1], weekday=0)
					elif ent.label_ == "RELATIVE_MONTH":
						target_date = target_date + relativedelta(months=date_part.month - reference_time.month)
					elif ent.label_ == "RELATIVE_YEAR":
						target_date = target_date + relativedelta(years=date_part.year - reference_time.year)
					elif ent.label_ == "RELATIVE_DATE":
						if "week" in ent.text.lower(): # If we're saying "last week", then we start on Monday (day 0) of last week and calculate from there
							timedelta = relativedelta(weeks=1, weekday=0)
						elif "month" in ent.text.lower():
							timedelta = relativedelta(months=1, day=1)
						elif "year" in ent.text.lower():
							timedelta = relativedelta(years=1, month=1, day=1)

						if "next" in ent.text.lower():
							target_date = target_date + timedelta
						elif "last" in ent.text.lower():
							target_date = target_date - timedelta
			
			for ent in date_entities:
				if ent.label_ in NAMES_OF_STATIC_DATETIME_TYPES:
					date_part, new_activated_parts = await self.infer_datetime(ent.text)
					activated_parts = activated_parts.union(new_activated_parts)

					if ent.label_ == "YEAR":
						target_date = target_date.replace(year=date_part.year)
					elif ent.label_ == "MONTH":
						target_date = target_date.replace(month=date_part.month)
					elif ent.label_ == "DAY_OF_MONTH":
						target_date = target_date.replace(day=date_part.day)
					elif ent.label_ == "DAY_OF_WEEK": # We assume we start on Monday from the current week
						target_date = target_date + relativedelta(days=NAMES_OF_DAYS.index(ent.text.lower()))
					elif ent.label_ == "TIME_OF_DAY": # Does nothing right now
						target_date = target_date.replace(hour=0, minute=0, second=0)

			return target_date, activated_parts

##########################################################################################
# Test functions
##########################################################################################
async def test_resolve_coref(text_analysis: TextAnalysis):
	test_texts = [(["Chatbot: I am so happy to see you using my coref package."],

			   		"Chatbot: It is very fast!"
					),

				  (["Twilli: Hey, Yuto-kun! How's it going?",
				  	"Yuto-kun: Hi Twilli! It's going great!",
					"Twilli: Glad to hear it! I'm doing pretty good too!",
					"Yuto-kun: That's good to hear."],

					"Twilli: What game do you feel like playing today?"
					),

				  (["Twilli: Wow, Minecraft is really hard!",
				  	"Yuto-kun: Yeah, it's really tough, but you're doing a good job!",
					"Twilli: Thank you!",
					"Yuto-kun: You're welcome!"],

				  	"Twilli: Now help me beat this boss!"
					),

				  (["Twilli: Where are you going?",
				  	"Twilli: Come back here!",
					"Twilli: Yuto-kun, what are you up to?",
					"Yuto-kun: I'm just having fun."],

				  	"Twilli: You're always just having fun."
					),

				  (["Twilli: Yuto-kun, how about you try harder?",
				  	"Yuto-kun: I don't wanna!",
					"Twilli: Oh my god this boss is so hard"],

				  	"Twilli: Don't you dare!" # Should not resolve to Yuto-kun
					),

					(["Twilli: Yuto-kun, how about you try harder?",
				  	"Yuto-kun: I don't wanna!"],

				  	"Twilli: I'm going to delete your code!"
					),

					(["Twilli: Yuto-kun, how about you try harder?",
				  	"Yuto-kun: I don't wanna!"],

				  	"Twilli: Hey! That's mine! That's not yours!"
					),
				  ]

	for test_context, test_sentence in test_texts:
		result = await helpers.time_function(text_analysis.resolve_corefs,
									   		 text_analysis._logger,
									   		 test_context, 
											 test_sentence, 
											 detailed_debug=False)

		print(f"'{test_sentence}' turned into '{result}'")

##########################################################################################
async def test_conjugate_verbs(text_analysis: TextAnalysis):
	test_texts = ["What game do Yuto-kun feel like playing?",
				  "Yeah, it's really tough, but Twilli're doing a good job!",
				  "Yuto-kun, why don't Yuto-kun try harder?",
				  "Why haven't Yuto-kun attacked Twilli yet?",
				  "Twilli'm going to delete Yuto-kun code."
				  ]

	for test_sentence in test_texts:
		result = await helpers.time_function(text_analysis.conjugate_verbs,
									   		 text_analysis._logger,
									   		 test_sentence, 
											 detailed_debug=True)

		print(f"'{test_sentence}' turned into '{result}'")

##########################################################################################
async def test_infer_datetime(text_analysis: TextAnalysis):
	queries = ["What did I do this year?",
			   "What did I do two years ago?",
			   "What did I do last year?",
			   "What did I do in 2022?",
			   "What did I do this month?",
			   "What did I do last month?",
			   "What did I do in February?",
			   "What did I do in June of last year?",
			   "What did I do last June?",
			   "What did I do in June two years ago?",
			   "What did I do this week?",
			   "What did I do last week?",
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
			   "What did I do tonight?",
			   "What did I do last night?",
			   "What did I do this morning?",
			   "What did I do yesterday morning?",
			   "What did I do this afternoon?",
			   "What did I do yesterday afternoon?",
			   "What did I do this evening?",
			   "What did I do yesterday evening?",
			   "What did I do half an hour ago?",
			   "What did I do a couple hours ago?",
			   "What did I do on February 20th, 2025 at 2:21pm?"
			   ]

	for query in queries:
		target_datetime, activated_parts = await helpers.time_function(text_analysis.infer_datetime, text_analysis._logger, query)

		print(f"[Query]: {query}")
		if target_datetime:
			print(f"Date inferred: {target_datetime}")
			print(f"Activated parts: {activated_parts}")
		else:
			print("No date inferred.")

		print()

async def main():
	text_analysis = TextAnalysis()
	await text_analysis.start()
	await test_resolve_coref(text_analysis)
	await text_analysis.stop()

if __name__ == "__main__":
	asyncio.run(main())