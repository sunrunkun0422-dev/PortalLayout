"""Build the 1,280 perspective views from the released panorama pairs."""
from portallayout.evaluation.stanford_views import prepare

if __name__ == "__main__":
    for area in ("area_3", "area_2", "area_5a", "area_4", "area_5b", "area_1", "area_6"):
        prepare(area)
