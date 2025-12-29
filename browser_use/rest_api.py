import os
from enum import Enum
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from browser_use import Agent, Browser
from browser_use.llm.base import BaseChatModel


class LlmProvider(str, Enum):
	browser_use = 'browser_use'
	openai = 'openai'
	anthropic = 'anthropic'
	google = 'google'
	groq = 'groq'
	ollama = 'ollama'


class LlmConfig(BaseModel):
	provider: LlmProvider = Field(default=LlmProvider.browser_use)
	model: str | None = None
	api_key: str | None = None
	base_url: str | None = None
	temperature: float | None = None


class RunAgentRequest(BaseModel):
	task: str
	instructions: str | None = None
	llm: LlmConfig = Field(default_factory=LlmConfig)
	max_steps: int = 100
	use_vision: bool | Literal['auto'] = 'auto'
	return_history: bool = False


class RunAgentResponse(BaseModel):
	success: bool | None
	final_result: str | None
	errors: list[str | None]
	urls: list[str | None]
	usage: dict[str, Any] | None
	history: list[dict[str, Any]] | None = None


def _build_task(task: str, instructions: str | None) -> str:
	if not instructions:
		return task
	return f"{instructions}\n\nTask:\n{task}"


def _get_api_key(llm: LlmConfig) -> str | None:
	if llm.api_key:
		return llm.api_key

	if llm.provider == LlmProvider.browser_use:
		return os.getenv('BROWSER_USE_API_KEY')
	if llm.provider == LlmProvider.openai:
		return os.getenv('OPENAI_API_KEY')
	if llm.provider == LlmProvider.anthropic:
		return os.getenv('ANTHROPIC_API_KEY')
	if llm.provider == LlmProvider.google:
		return os.getenv('GOOGLE_API_KEY')
	if llm.provider == LlmProvider.groq:
		return os.getenv('GROQ_API_KEY')
	return None


def _create_llm(llm: LlmConfig) -> BaseChatModel:
	api_key = _get_api_key(llm)

	if llm.provider == LlmProvider.browser_use:
		from browser_use import ChatBrowserUse

		return ChatBrowserUse()

	if llm.provider == LlmProvider.openai:
		from browser_use import ChatOpenAI

		if not api_key:
			raise HTTPException(status_code=400, detail='Missing API key for OpenAI. Provide llm.api_key or set OPENAI_API_KEY.')
		kwargs: dict[str, Any] = {}
		if llm.base_url:
			kwargs['base_url'] = llm.base_url
		if llm.temperature is not None:
			kwargs['temperature'] = llm.temperature
		return ChatOpenAI(model=llm.model or 'gpt-4o', api_key=api_key, **kwargs)

	if llm.provider == LlmProvider.anthropic:
		from browser_use import ChatAnthropic

		if not api_key:
			raise HTTPException(
				status_code=400,
				detail='Missing API key for Anthropic. Provide llm.api_key or set ANTHROPIC_API_KEY.',
			)
		kwargs = {}
		if llm.base_url:
			kwargs['base_url'] = llm.base_url
		if llm.temperature is not None:
			kwargs['temperature'] = llm.temperature
		return ChatAnthropic(model=llm.model or 'claude-sonnet-4-0', api_key=api_key, **kwargs)

	if llm.provider == LlmProvider.google:
		from browser_use import ChatGoogle

		if not api_key:
			raise HTTPException(status_code=400, detail='Missing API key for Google. Provide llm.api_key or set GOOGLE_API_KEY.')
		kwargs = {}
		if llm.temperature is not None:
			kwargs['temperature'] = llm.temperature
		return ChatGoogle(model=llm.model or 'gemini-flash-latest', api_key=api_key, **kwargs)

	if llm.provider == LlmProvider.groq:
		from browser_use import ChatGroq

		if not api_key:
			raise HTTPException(status_code=400, detail='Missing API key for Groq. Provide llm.api_key or set GROQ_API_KEY.')
		kwargs = {}
		if llm.base_url:
			kwargs['base_url'] = llm.base_url
		if llm.temperature is not None:
			kwargs['temperature'] = llm.temperature
		return ChatGroq(model=llm.model or 'meta-llama/llama-4-maverick-17b-128e-instruct', api_key=api_key, **kwargs)

	if llm.provider == LlmProvider.ollama:
		from browser_use import ChatOllama

		host = llm.base_url or os.getenv('OLLAMA_HOST')
		return ChatOllama(model=llm.model or 'llama3.1', host=host)

	raise HTTPException(status_code=400, detail=f'Unsupported provider: {llm.provider}')


app = FastAPI(title='browser-use REST API')


@app.get('/health')
async def health() -> dict[str, str]:
	return {'status': 'ok'}


@app.post('/v1/run', response_model=RunAgentResponse)
async def run_agent(req: RunAgentRequest) -> RunAgentResponse:
	llm = _create_llm(req.llm)
	browser = Browser()
	agent = Agent(task=_build_task(req.task, req.instructions), llm=llm, browser=browser, use_vision=req.use_vision)

	try:
		history = await agent.run(max_steps=req.max_steps)
		payload_history = [h.model_dump() for h in history.history] if req.return_history else None
		usage = history.usage.model_dump(mode='json') if history.usage is not None else None
		return RunAgentResponse(
			success=history.is_successful(),
			final_result=history.final_result(),
			errors=history.errors(),
			urls=history.urls(),
			usage=usage,
			history=payload_history,
		)
	finally:
		await agent.close()
