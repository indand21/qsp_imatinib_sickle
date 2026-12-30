"""Descriptive randomized-phase blood-count flags and ascertainment diagnostics."""
import numpy as np
import pandas as pd

from . import msh_policy


def flags(anc,plt,hb,retic,hb0):
    """Count units 10^9/L. Review proxy uses plausible units only, no retic criterion."""
    toxic,near=msh_policy.classify_counts(anc,plt,hb,retic,hb0)
    strict=(anc<2.)|(plt<80.)|((retic<80.)&(hb<9.))|(hb<4.5)|(
        (hb0>7.)&(retic<320.)&(hb>=4.5)&(hb<=5.))
    return dict(protocol_toxic=strict,simulator_toxic=toxic,including_pretoxic=toxic|near,
                review_proxy=(anc<2.5)|(plt<95.)|(hb<5.3),
                low_anc=anc<2.,low_platelets=plt<80.,low_arc_and_hb=(retic<80.)&(hb<9.),
                severe_or_falling_hb=(hb<4.5)|((hb0>7.)&(retic<320.)&(hb>=4.5)&(hb<=5.)))


def observed_counts(data):
    """All mapped measurements and a pre-transfusion analysis, by assigned arm.

    An observed positive criterion suffices even if other counts are missing.
    Negative results require a complete panel. Missing expected visits cannot
    be identified without a mapping of attempted visits out of the release.
    """
    people=data["participants"].set_index("id")
    visits=data["visits"].copy()
    holds=data["holds"][data["holds"].reason.eq("toxicity")]
    excluded_after=visits.loc[visits.transfusion==1].groupby("id").day.min()
    variants={"all_mapped":visits,
              "before_first_transfusion":visits[visits.day<visits.id.map(excluded_after).fillna(np.inf)]}
    rows=[]
    for scope,frame in variants.items():
        for arm,roster in people.groupby("arm"):
            g=frame[frame.id.isin(roster.index)].copy()
            labeled=holds[holds.id.isin(roster.index)]
            if scope=="before_first_transfusion":
                labeled=labeled[labeled.day<labeled.id.map(excluded_after).fillna(np.inf)]
            keys=pd.MultiIndex.from_frame(labeled[["id","day"]])
            linked=pd.MultiIndex.from_frame(g[["id","day"]]).isin(keys)
            hb0=g.id.map(people.hb).to_numpy(float)
            observed=flags(*(g[k].to_numpy(float) for k in ("anc","plt","hb","retic")),hb0)
            any_count=g[["anc","plt","hb","retic"]].notna().any(axis=1).to_numpy()
            for k in ("protocol_toxic","including_pretoxic","review_proxy"):
                columns=["anc","plt","hb"]
                if k!="review_proxy":
                    columns.append("retic")
                complete=g[columns].notna().all(axis=1).to_numpy()
                if k!="review_proxy":
                    complete &= np.isfinite(hb0)
                flag=observed[k]
                positive=set(g.loc[flag,"id"])
                any_panel=set(g.loc[complete,"id"])
                incomplete=set(g.loc[any_count&~complete,"id"])
                unknown=set(roster.index)-positive-(any_panel-incomplete)
                rows.append(dict(scope=scope,arm=arm,definition=k,roster_n=len(roster),
                    rows_with_any_count=int(any_count.sum()),rows_complete=int(complete.sum()),
                    people_without_count=len(roster)-g.loc[any_count,"id"].nunique(),
                    people_with_incomplete_panel=len(incomplete),
                    people_ever_flagged=len(positive),
                    people_no_flags_in_complete_panels_only=len(roster)-len(positive)-len(unknown),
                    people_unresolved=len(unknown),
                    documented_min_pct=100*len(positive)/len(roster),
                    people_with_toxicity_hold=labeled.id.nunique(),
                    people_flag_and_same_day_hold=g.loc[flag&linked,"id"].nunique(),
                    hold_rows=len(labeled),hold_rows_with_count=int((linked&any_count).sum()),
                    hold_rows_with_flag=int((linked&flag).sum())))
    return pd.DataFrame(rows)
