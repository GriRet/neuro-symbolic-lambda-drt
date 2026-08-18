import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List


@dataclass
class DecisionRow:
    text: str
    label: float
    group_id: str
    aid: str
    gold_aids: str
    metadata: Dict[str, Any]


class PreferenceDatasetBuilder:
    """
    Build SFT-style rows from decision points.
    """

    def build_rows(
        self,
        decision_points: List[Dict[str, Any]],
        encode_action: Callable[[Any, Any], str],
    ) -> List[DecisionRow]:
        rows: List[DecisionRow] = []
        for point in decision_points:
            state = point["state"]
            actions = point["actions"]
            gold_ids = point["gold_aids"]
            gold_set = set(gold_ids)
            gold_json = json.dumps(sorted(gold_ids))
            for action in actions:
                rows.append(
                    DecisionRow(
                        text=encode_action(state, action),
                        label=1.0 if action.aid in gold_set else 0.0,
                        group_id=f'{state.data.get("sentence_id", "")}_step{state.step}',
                        aid=action.aid,
                        gold_aids=gold_json,
                        metadata={
                            "decision_type": state.data.get("decision_type", ""),
                            "stage": state.data.get("stage", ""),
                        },
                    )
                )
        return rows
