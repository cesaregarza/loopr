import polars as pl
import pytest

from loopr.core.connectivity import analyze_graph_connectivity
from loopr.core.preparation import prepare_graph_inputs


@pytest.mark.parametrize("reverse", [False, True])
def test_sparse_components_use_edge_presence_and_break_ties_by_id(reverse):
    # Consecutive IDs above 2**53 must not be collapsed via a float conversion.
    base = 2**53
    matches = pl.DataFrame({
        "winners": [[base + 3], [base + 2], [base + 5]],
        "losers": [[base + 1], [base + 1], [base + 4]],
        "share": [1.0, 0.0, 1.0],
        "weight": [1.0, 0.0, 1.0],
    })
    if reverse:
        matches = matches.reverse()

    report = analyze_graph_connectivity(prepare_graph_inputs(matches))
    assert report.component_count == 2
    assert report.largest_component_entity_ids == (base + 1, base + 2, base + 3)
    assert report.largest_component_share_fraction == 0.5
