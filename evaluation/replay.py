"""Replay synthetic cases through the real policy and a mocked Ollama transport."""

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from backend.app.agent.rules import recommend_next_step
from backend.app.explanation_options import explanation_options
from backend.app.explanation_service import explain_decision
from backend.app.knowledge import ground_decision, load_knowledge
from backend.app.llm import ExplanationFailure, generate_explanation
from backend.app.model_config import ModelSettings
from backend.app.models.case import Case
from evaluation.run_explanation_checks import SCENARIOS, reading
from evaluation.run_fresh_explanation_checks import FRESH_SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
CASES = {name: (action, changes) for name, action, changes in SCENARIOS + FRESH_SCENARIOS}


async def replay(name, reply="reviewed"):
    expected, changes = CASES[name]
    case = Case.model_validate({
        "case_id": f"eval_{name}", "origin": "synthetic", "platform": "windows_pc",
        "symptom": "packet_loss", "player_description": "Synthetic packet loss",
        "connection_type": "ethernet", "observations": [reading(8)], **changes,
    })
    decision = ground_decision(recommend_next_step(case), load_knowledge(ROOT / "knowledge"))
    if decision.action_id != expected:
        raise RuntimeError(f"{name}: expected {expected}, got {decision.action_id}")

    async def simulate(step):
        def respond(request):
            if reply == "offline":
                raise httpx.ConnectError("Simulated outage", request=request)
            # Choose the first available supporting card when there is one.
            allowed = explanation_options(step)
            option = next((key for key in allowed if key != "step"), "step")
            payload = {"option_id": option}
            if reply == "invented":
                payload["explanation"] = "The data centre definitely caused the problem."
            return httpx.Response(200, json={
                "done": True, "done_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(payload)},
            })

        return await generate_explanation(
            step, settings=ModelSettings(provider="ollama"), transport=httpx.MockTransport(respond)
        )

    try:
        result = await explain_decision(decision, generator=simulate)
    except ExplanationFailure as exc:
        expected_error = {"offline": 503, "invented": 502}.get(reply)
        if exc.status_code != expected_error or decision.kind == "report":
            raise
        status = f"rejected_{exc.status_code}"
        text = decision.message
    else:
        if decision.kind != "report" and reply != "reviewed":
            raise RuntimeError("Invalid provider reply unexpectedly accepted")
        status = "report_no_model" if decision.kind == "report" else "reviewed_option"
        text = result.explanation
    if text.split("\n\n")[0] != decision.message:
        raise RuntimeError("Recommendation changed in transit")
    return {
        "scenario": name, "reply": reply, "action": decision.action_id,
        "outcome": status, "text": text, "sources": decision.source_ids,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(CASES))
    parser.add_argument("--reply", choices=("reviewed", "invented", "offline"), default="reviewed")
    parser.add_argument("--json", action="store_true", help="Emit one JSON array")
    args = parser.parse_args()
    rows = [await replay(name, args.reply) for name in ([args.case] if args.case else CASES)]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("Synthetic cases | Mock provider | No external calls")
    for row in rows:
        print(f"{row['scenario']:37} {row['action']:34} {row['outcome']}")
        if args.case:
            print(row["text"])
            print("Sources:", ", ".join(row["sources"]) or "policy only")


if __name__ == "__main__":
    asyncio.run(main())
