"""Canonical parser upgrades retain prior derivatives without review promotion."""
from pathlib import Path
import copy,json,sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.docling_import import (equivalent_configuration, retain_previous_derivative,
                                 select_profile, semantic_configuration)


def test_previous_reviewed_derivative_and_manifest_are_retained(tmp_path):
    old=tmp_path/'old.md';old.write_text('Reviewed equation correction and source annotation.\n')
    prior=[{'source_pdf':'source.pdf','converter':'older-parser','extraction_status':'needs_review','review_notes':['source checked on page3']}]
    retained,metadata=retain_previous_derivative(old,tmp_path/'new',prior)
    old_bytes=retained.read_bytes(),metadata.read_bytes()
    old.write_text('New unreviewed Docling derivative.\n')
    assert retained.read_text()=='Reviewed equation correction and source annotation.\n'
    assert json.loads(metadata.read_text())['prior_rows']==prior
    # Retaining the same prior input is idempotent and never replaces history.
    old.write_bytes(retained.read_bytes())
    retain_previous_derivative(old,tmp_path/'new',prior)
    assert old_bytes==(retained.read_bytes(),metadata.read_bytes())


def test_missing_prior_markdown_still_retains_failed_conversion_metadata(tmp_path):
    prior=[{'source_pdf':'source.pdf','converter':'older-parser','extraction_status':'pdf_conversion_failed'}]
    retained,metadata=retain_previous_derivative(tmp_path/'missing.md',tmp_path/'new',prior)
    assert not retained.exists()
    row=json.loads(metadata.read_text())
    assert row['prior_rows']==prior and row['prior_markdown_existed'] is False
    assert row['prior_markdown_sha256'] is None


def test_generated_asset_detection_ignores_math_and_prose_but_keeps_missing_image_targets():
    from tools.docling_assets import local_asset_targets
    text='[M](x) is a mathematical expression. [see note]('+('prose '*100)+')\n'
    text+='![Diagram](images/missing.png)\n[Original page 2 facsimile](../images/page-0002.png)\n'
    text+='[citation](https://example.org/source)\n![Remote](https://example.org/figure.png)\n'
    assert list(local_asset_targets(text))==['images/missing.png','../images/page-0002.png']


def _profile_configuration():
    return {'source_sha256':'a'*64,'source_pdf':'propulsion_texts/book.pdf',
            'versions':{'docling':'2.139.0','docling-core':'2.101.1'},
            'options':{'do_chart_extraction':False,
                       'ocr_options':{'mode':'full_page','scale':6.0,'lang':['eng','fra']},
                       'images_scale':6.0,
                       'chart_extraction_options':{'model_spec':{
                           'supported_engines':['api_ollama','transformers','mlx'],
                           'stop_strings':['first','second']}}},
            'markdown_export':{'traverse_pictures':True}}


def test_only_set_valued_supported_engines_order_is_ignored_without_mutation():
    original=_profile_configuration();before=copy.deepcopy(original);permuted=copy.deepcopy(original)
    permuted['options']['chart_extraction_options']['model_spec']['supported_engines'].reverse()
    assert equivalent_configuration(original,permuted)
    assert semantic_configuration(original)==semantic_configuration(permuted)
    assert original==before  # cache identity normalization does not rewrite provenance
    for path in [('options','ocr_options','lang'),
                 ('options','chart_extraction_options','model_spec','stop_strings')]:
        changed=copy.deepcopy(original);cursor=changed
        for key in path[:-1]:cursor=cursor[key]
        cursor[path[-1]].reverse()
        assert not equivalent_configuration(original,changed)


@pytest.mark.parametrize('path,value',[
    (('options','ocr_options','scale'),3.0),
    (('options','ocr_options','mode'),'default'),
    (('options','images_scale'),3.0),
    (('source_sha256',),'b'*64),
    (('source_pdf',),'propulsion_texts/other.pdf'),
    (('versions','docling'),'changed-version'),
    (('markdown_export','traverse_pictures'),False),
    (('options','chart_extraction_options','model_spec','supported_engines'),['transformers']),
])
def test_real_source_ocr_version_and_export_changes_are_not_cache_equivalent(path,value):
    original=_profile_configuration();changed=copy.deepcopy(original);cursor=changed
    for key in path[:-1]:cursor=cursor[key]
    cursor[path[-1]]=value
    assert not equivalent_configuration(original,changed)


def _stored_profile(namespace,name,configuration,ranges):
    directory=namespace/name;directory.mkdir(parents=True)
    config=directory/'config.json'
    config.write_text(json.dumps(configuration,indent=1)+'\n')
    for first,last in ranges:
        (directory/f'p{first:04}-{last:04}.meta.json').write_text(json.dumps({'page_range':[first,last]}))
    return directory,config.read_bytes()


def test_resume_selects_most_completed_equivalent_legacy_profile_and_preserves_config(tmp_path):
    config=_profile_configuration();permuted=copy.deepcopy(config)
    permuted['options']['chart_extraction_options']['model_spec']['supported_engines'].reverse()
    old,old_bytes=_stored_profile(tmp_path,'book-readable-render6-old',config,
                                  [(i,i+15) for i in range(1,97,16)])
    new,new_bytes=_stored_profile(tmp_path,'book-readable-render6-new',permuted,[(1,16),(17,32)])
    different=copy.deepcopy(config);different['options']['ocr_options']['scale']=3.0
    _stored_profile(tmp_path,'book-readable-render6-more-but-different',different,[(1,200)])
    chosen,retained=select_profile(tmp_path,'book-readable-render6',permuted)
    assert chosen==old and retained==config
    assert (old/'config.json').read_bytes()==old_bytes
    assert (new/'config.json').read_bytes()==new_bytes
    assert retained['options']['chart_extraction_options']['model_spec']['supported_engines']==[
        'api_ollama','transformers','mlx']


def test_new_profile_fingerprint_is_order_stable_and_changes_with_ocr_scale(tmp_path):
    config=_profile_configuration();permuted=copy.deepcopy(config)
    permuted['options']['chart_extraction_options']['model_spec']['supported_engines'].reverse()
    first,_=select_profile(tmp_path,'book-readable-render6',config)
    second,_=select_profile(tmp_path,'book-readable-render6',permuted)
    assert first==second and not first.exists()
    changed=copy.deepcopy(config);changed['options']['ocr_options']['scale']=3.0
    third,_=select_profile(tmp_path,'book-readable-render6',changed)
    assert third!=first


@pytest.mark.parametrize('field',['source_sha256','versions','markdown_export'])
def test_more_completed_profile_with_wrong_source_version_or_export_is_not_selected(tmp_path,field):
    wanted=_profile_configuration();different=copy.deepcopy(wanted)
    different[field]={'source_sha256':'b'*64,
                      'versions':{'docling':'different'},
                      'markdown_export':{'traverse_pictures':False}}[field]
    _stored_profile(tmp_path,'profile-more-but-wrong',different,[(1,200)])
    valid,_=_stored_profile(tmp_path,'profile-valid',wanted,[(1,16)])
    chosen,retained=select_profile(tmp_path,'profile',wanted)
    assert chosen==valid and retained==wanted


def test_missing_export_identity_does_not_silently_reuse_a_traversed_profile(tmp_path):
    wanted=_profile_configuration();legacy=copy.deepcopy(wanted);legacy.pop('markdown_export')
    old,_=_stored_profile(tmp_path,'profile-old',legacy,[(1,96)])
    chosen,config=select_profile(tmp_path,'profile',wanted)
    assert chosen!=old and not chosen.exists() and config==wanted
