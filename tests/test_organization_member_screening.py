import numpy as np
import pytest
from honf_forward_core.interaction_reused_member_routing.organization_screening import member_mass, shortlist


def stage(name, ids, receivers, coefficients):
    a=np.asarray(coefficients,dtype=float)[None,...]
    allowed=np.any(a>0,axis=1)
    return dict(stage=name,route='mm',receiver_role='M',donor_role='M',source_state_version='original',
        allowed=allowed,gate=allowed.astype(float),coefficients=a,donor_ids=np.array([ids]),receiver_ids=np.array([receivers]))


def test_equal_stage_weight_and_original_ids():
    first=stage('one',[7,2],[8,9],[[[2,0],[1,1]],[[1,1],[3,1]]])
    second=stage('two',[2],[8],[[[1]]])
    mass,records=member_mass([first,second],[2,7,20])
    np.testing.assert_allclose(mass,[.65625,.34375,0])
    assert records[0]['contributing_head_rows']==4 and records[1]['contributing_head_rows']==1


def test_policy_changes_target_and_geometry_parity_is_permutation_invariant():
    ids=[8,4,7]; edits={'near':[1.,0.,0.],'far':[0.,2.,0.]}
    assert shortlist(ids,[1,1,1],edits)['selected']=='near'
    result=shortlist(ids,[.8,.1,.1],edits)
    assert result['selected']=='far' and result['priority_member_ids']==[8]
    rev={k:x[::-1] for k,x in edits.items()}
    assert shortlist(ids[::-1],[.1,.1,.8],rev)['selected']=='far'


def test_flat_ties_keep_all_members_and_sort_wind_rows_numerically():
    result=shortlist([3,9],[.5,.5],{'100':[2,1],'21':[1,2]})
    assert result['selected']=='21' and result['priority_member_ids']==[3,9]


def test_zero_support_falls_back_and_missing_identifiers_fail():
    np.testing.assert_allclose(member_mass([], [24,7])[0],[.5,.5])
    with pytest.raises(ValueError,match='map uniquely'):
        member_mass([stage('bad',[4],[2],[[[1]]])],[5,6])
