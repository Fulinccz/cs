from __future__ import annotations

import time
from typing import Any

from agent_evaluator.app.models.schemas import AgentRequest, AgentResponse


class AgentService:
    """可扩展的 agent 调用封装。

    当前默认实现：
    - mock_echo: 直接返回 prompt

    你可以在这里继续扩展：
    - 调用内部 HTTP agent 服务
    - 调用 OpenAI / model provider
    - 调用多轮 workflow
    """

    def run(self, request: AgentRequest) -> AgentResponse:
        start = time.perf_counter()
        output_text, raw_response = self._dispatch(request)
        latency_ms = (time.perf_counter() - start) * 1000
        return AgentResponse(
            agent_name=request.agent_name,
            output_text=output_text,
            latency_ms=latency_ms,
            raw_response=raw_response,
        )

    def _dispatch(self, request: AgentRequest) -> tuple[str, dict[str, Any]]:
        if request.agent_name == "mock_echo":
            return request.prompt, {"mode": "mock_echo"}
        if request.agent_name == "mock_keyword":
            return self._mock_keyword(request.prompt), {"mode": "mock_keyword"}
        raise ValueError(f"Unsupported agent_name: {request.agent_name}")

    @staticmethod
    def _mock_keyword(prompt: str) -> str:
        prompt_lower = prompt.lower()
        if "capital of france" in prompt_lower:
            return "Paris"
        if "2 + 2" in prompt_lower:
            return "4"
        return prompt.splitlines()[0][:200]
