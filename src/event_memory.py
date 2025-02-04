from openai import AsyncOpenAI

##########################################################################################
# Event Memory
#  - Manages memories for yuto
#  - Prioritizes what to remember, summarizes information, and puts em safely away
##########################################################################################
class EventMemory():
	def __init__(self):
		

	async def start(self):
		pass

	async def run(self):
		pass

	async def stop(self):
		pass


	##########################################################################################
	# Classify chat messages
	##########################################################################################
	async def classify_chat(self, text):
		pass
	
	async def add_moment(self, moment):
		pass

	##########################################################################################
	# Groups moments up into events
	##########################################################################################
	async def check_for_event(self, moments):
		SYSTEM_MESSAGE = f"""
		You are an event-boundary classifier. Your task is to determine if a newly arrived observation 
		(description) should be grouped into the same event as previous observations, or if it represents 
		a new event boundary.

		**Guidelines:**
		1. Consider the thematic context, participants, location, or activities from the “previous 
		observations.”
		2. If the new observation is thematically consistent and describes a continuation of the 
		same context, respond with “SAME”.
		3. If the new observation indicates a clear shift in context—such as a different setting, 
		new or significantly different activity, change in participants, or notable transition—respond with “NEW”.
		4. Output only one line with the word 'SAME' or 'NEW' followed by a concise reason in one or two sentences.

		Please respond strictly in the format below (without additional commentary):

		SAME or NEW
		Reason: [Brief explanation here]
		"""

		content = [SYSTEM_MESSAGE]
		user_message = "Here are the recent consecutive observations:\n"

			# Add all the moments
		for idx, moment in enumerate(moments, start=1):
			user_message += moment["summary"] + "\n"

				# Add all but the last moment
			if idx == len(self._moment_description_list):
				break
		
		user_message += "\nThe newest moment is:\n"
		user_message += self._moment_description_list[-1]["summary"] + "\n"

		user_message += f"""
		Does this belong to the same event, or is this a new event? 
		Please respond with SAME or NEW and a brief reason.
		"""
		content.append(user_message)
		self._model.generate_content_async(content)

	##########################################################################################
	# Asks GPT for a description of the current second
	##########################################################################################
	async def _classify_moment(self, text):
		SYSTEM_MESSAGE = f"""
		You are an AI assistant helping to analyze gameplay events. Your task is to describe events in a concise but engaging way and classify their note-worthiness on a scale from 0 to 4.

		Event Classification:
		- **Tier 0 (Ignorable)**: Minor UI changes, navigating menus, idle walking.
		- **Tier 1 (Low)**: Picking up common items, minor interactions, small enemy encounters.
		- **Tier 2 (Medium)**: Completing an objective, solving a puzzle, moderate combat.
		- **Tier 3 (High)**: Major enemy defeat, unexpected event, sudden attack.
		- **Tier 4 (Critical)**: Game over, boss fights, rare glitches, highly emotional moments.

		Your response should include:
		1. A short but engaging description of the event.
		2. The tier classification (e.g., "Tier 3: You got jumpscared by a zombie popping out of a vent").
		3. If multiple events occur, list them in order of importance.

		Do not include **Tier 0 events** in your response unless directly relevant to a higher-tier event.
		"""