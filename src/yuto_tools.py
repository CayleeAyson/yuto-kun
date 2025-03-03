from google.genai import types
import helpers
import os

class YutoTools():
    def __init__(self):
        self._tools = []
        
        self._logger = helpers.init_logger(__name__, self.__class__.__name__)

    def add_tool(self, tool):
        self._logger.info(f"Adding tool {tool}")
        self._tools.append(tool)

    def get_tools(self):
        return self._tools

