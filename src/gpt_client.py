import asyncio
from openai import AsyncOpenAI
from openai import OpenAI
import os

##########################################################################################
# GPTClient
#  - Manages the GPT session
#  - Makes API Calls
#  - Chains messages together to create a persistent context
##########################################################################################
class GPTClient:
    def __init__(self, 
    	         api_key = os.environ.get("OPENAI_API_KEY"), 
    	         model = "gpt-4o-mini-2024-07-18", 
    	         temperature:float = 0.7):

        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._messages = []  # To store conversation history

        self._client = OpenAI(api_key=self._api_key)
        self._async_client = AsyncOpenAI(api_key=self._api_key)

    ##########################################################################################
    # Releases the resources used by the client
    ##########################################################################################
    def release(self):
        self._client.close()
        self._async_client.close()

    ##########################################################################################
    # Adds a system message prompt to the conversation
    ##########################################################################################
    def add_system_message(self, content: str):
        self._messages.append({"role": "system", "content": content})

	##########################################################################################
    # Adds an assistant message to the conversation
    ##########################################################################################
    def add_assistant_message(self, content: str):
        self._messages.append({"role": "assistant", "content": content})

	##########################################################################################
    # Adds a user message prompt to the conversation
    ##########################################################################################
    def add_user_message(self, content: str):
        self._messages.append({"role": "user", "content": content})

	##########################################################################################
    # Remove the last message from the conversation
    #  - offset is how far from the last element
    ##########################################################################################
    def remove_last_message(self, offset=0):
        if self._messages and offset == 0:
            self._messages.pop()
        else:
            self._messages.remove(len(self._messages) - offset - 1)

	##########################################################################################
    # Makes an async API call using the current messages and retrieves the response, 
    # and then appends it to the conversation for further API calls 
    ##########################################################################################
    async def async_get_response(self) -> str:
        try:
            response = await self._async_client.chat.completions.create(
                model=self._model,
                messages=self._messages,
                temperature=self._temperature
            )
            assistant_message = response.choices[0].message.content
            return assistant_message

        except Exception as e:
            return f"Error: {e}"
        
    ##### [NOTE] [TODO]
    # I created a synchronous version of the function because voice_recorder specifically
    # runs on a seperate thread, and a synchronous callback is required right now. There's
    # almost certainly a better way to do it, but we'll figure it out later lol.
    #
    # I have a feeling this is bad practice and may cause issues later down the road because
    # both functions are operating on the same data. Especially because the function below
    # is being called by a different thread. There may be race conditions. Keep it in mind!
    ##########################################################################################

    ##########################################################################################
    # Makes a synchronous API call using the current messages and retrieves the response, 
    # and then appends it to the conversation for further API calls 
    ##########################################################################################
    def get_response(self) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=self._messages,
                temperature=self._temperature
            )
            assistant_message = response.choices[0].message.content
            return assistant_message

        except Exception as e:
            return f"Error: {e}"

	##########################################################################################
    # Resets the context, erasing the entiure conversation
    ##########################################################################################
    def reset_context(self):
        self.messages = []

##########################################################################################
# Main test driver
##########################################################################################
async def main():
    gpt_client = GPTClient()

    	# Add a system message to define the behavior of the assistant
    gpt_client.add_system_message("You are a helpful assistant that answers questions clearly and concisely.")

    	# Add user messages and get responses
    gpt_client.add_user_message("What is the capital of France?")
    response = await gpt_client.async_get_response()
    print("Assistant:", response)

    gpt_client.add_user_message("Can you explain why it is the capital?")
    response = await gpt_client.async_get_response()
    print("Assistant:", response)

    	# Reset the context if needed
    gpt_client.reset_context()

	# Run the example
if __name__ == "__main__":
    asyncio.run(main())
