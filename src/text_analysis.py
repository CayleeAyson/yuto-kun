import spacy
import asyncio
import helpers
import re

from fastcoref import LingMessCoref
from sentence_transformers import SentenceTransformer
import spacy
import logging

from torch import Tensor
from datasets.utils.logging import disable_progress_bar
disable_progress_bar()
##########################################################################################
# Analyizes and modifies text
##########################################################################################
class TextAnalysis:
	_instance = None

	def __new__(cls, *args, **kwargs):
		if cls._instance is None:
			cls._instance = super().__new__(cls)
		return cls._instance

	def __init__(self, embedding_model_name='Snowflake/snowflake-arctic-embed-l-v2.0'):
		self._started = False

		self._nlp = None
		self._fcoref = None

		self._embedding_model = None
		self._embedding_model_name = embedding_model_name

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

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

			self._logger.info("Loaded 'en_core_web_sm' model.")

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
	
	##########################################################################################
	# Replaces pronouns with their respective nouns
	# Sentence is a chat message, usually prefixed with a speaker
	##########################################################################################
	async def resolve_corefs(self, context:list[str], sentence, detailed_debug=False):
		if self._started is False:
			self._logger.error("TextAnalysis not started!")
			return

			# If the pronoun is first person, replace with the speaker
			# This helps future coreference resolutions too
		if ':' in sentence:
			speaker = sentence.split(":", 1)[0]
			
			pattern = re.compile(r"\b(I|I'm|me|myself)\b", re.IGNORECASE)
			sentence = pattern.sub(speaker, sentence)

		full_text = "\n".join(context + [sentence])

			# Get clusters
		doc = await asyncio.to_thread(self._nlp, full_text)
		prediction = self._fcoref.predict([token.text for token in doc], is_split_into_words=True)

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

		return conjugated_sentence

	##########################################################################################
	# Conjugates verbs
	##########################################################################################
	async def conjugate_verbs(self, sentence, detailed_debug=False):
		doc = await asyncio.to_thread(self._nlp, sentence)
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
						self._logger.debug(f"Auxiliary Verb='{verb_token_to_conjugate.text}'") 
						self._logger.debug(f"Conjugated verb='{text_tokens[verb_index]}'") 

		reformed_sentence = " ".join(text_tokens)
		
			# Manually fixes spacing issues from tokenization
		reformed_sentence = re.sub(r"\s+(n't|'s|'re|!|,|\.|\?)", r"\1", reformed_sentence)
		reformed_sentence = re.sub(r'\s*-\s*', '-', reformed_sentence)

			# Capitlizes sentence
		reformed_sentence = reformed_sentence[0].upper() + reformed_sentence[1:]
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
	# Turns a list of text tokens to a string
	##########################################################################################
	async def list_of_tokens_to_string(self, text_tokens:list[str]) -> str:
		return " ".join(text_tokens)
	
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
async def main():
	text_analysis = TextAnalysis()
	await text_analysis.start()
	await test_resolve_coref(text_analysis)
	await text_analysis.stop()

if __name__ == "__main__":
	asyncio.run(main())