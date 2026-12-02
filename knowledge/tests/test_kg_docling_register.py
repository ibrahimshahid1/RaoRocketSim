"""Source identity, exact-copy aliases and immutable/reading-view separation."""
from pathlib import Path
import hashlib
import json
import sqlite3
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.docling_assets import local_asset_targets, rewrite_local_asset_targets
from tools.docling_register import (banked_batch_markdown, normalized_identifier,
                                    resolve_input, synchronize_aliases)
from tools.docling_readback import body_fts_probe, page_blocks, text_presence, verify_assets


def _identity(tmp_path):
    root=tmp_path/'repo';corpus=root/'propulsion_texts';corpus.mkdir(parents=True)
    external=tmp_path/'Downloads'/'paper (1).pdf';external.parent.mkdir()
    external.write_bytes(b'PDF source identity fixture')
    copied=corpus/external.name;copied.write_bytes(external.read_bytes())
    return root,external,copied,hashlib.sha256(external.read_bytes()).hexdigest()


@pytest.mark.parametrize('inventory_kind',['external_identity','copy_inventory'])
def test_downloads_input_is_bound_to_verified_corpus_alias(tmp_path,inventory_kind):
    root,external,copied,sha=_identity(tmp_path)
    entry={'source_pdf':str(external),'sha256':sha}
    if inventory_kind=='copy_inventory':
        entry.update(input_pdf=str(external),source_pdf='propulsion_texts/'+copied.name)
    result=resolve_input(entry,root=root)
    assert result['input_pdf']==str(external)
    assert result['source_pdf']=='propulsion_texts/paper (1).pdf'
    assert result['inventory_source_pdf']==entry['source_pdf']
    assert result['sha256']==sha


def test_matching_other_payload_row_does_not_hide_wrong_alias_bytes(tmp_path):
    root,external,copied,sha=_identity(tmp_path)
    copied.write_bytes(b'wrong file under requested alias')
    (copied.parent/'other.pdf').write_bytes(external.read_bytes())
    with pytest.raises(ValueError,match='corpus alias SHA'):
        resolve_input({'source_pdf':str(external),'sha256':sha},root=root)


def test_original_input_hash_is_checked_independently(tmp_path):
    root,external,copied,sha=_identity(tmp_path)
    external.write_bytes(b'replaced Downloads file')
    with pytest.raises(ValueError,match='Original input PDF SHA'):
        resolve_input({'source_pdf':str(external),'sha256':sha},root=root)


def test_explicit_alias_cannot_escape_corpus(tmp_path):
    root,external,copied,sha=_identity(tmp_path)
    with pytest.raises(ValueError,match='escapes propulsion_texts'):
        resolve_input({'source_pdf':str(external),'sha256':sha,
                       'corpus_path':'../outside.pdf'},root=root)


def test_alias_update_retains_old_derivative_row_and_unifies_canonical_choice(tmp_path):
    root,external,copied,sha=_identity(tmp_path)
    shorter=copied.parent/'a.pdf';shorter.write_bytes(copied.read_bytes())
    primary={'source_pdf':copied.name,'source_container':copied.name,'sha256':sha,
             'converter':'docling','output_markdown':'markdown/new.md',
             'docling_artifacts':'artifacts','source_identifier':'10.1234/source',
             'docling_reading_view':'artifacts/reading_views/v1'}
    old={'source_pdf':'a.pdf','source_container':'a.pdf','sha256':sha,
         'converter':'old-parser','output_markdown':'markdown/old.md'}
    before=dict(old);rows=[primary,old]
    result=synchronize_aliases(rows,[resolve_input({'source_pdf':str(external),'sha256':sha},root=root)],
                               {sha:primary},root=root)
    assert result[1]['converter']=='docling'
    assert result[1]['output_markdown']=='markdown/new.md'
    assert result[1]['docling_reading_view']=='artifacts/reading_views/v1'
    assert result[1]['source_pdf']=='a.pdf'
    history=list((root/'artifacts/alias_history').glob('*.json'))
    assert len(history)==1 and json.loads(history[0].read_text())==before
    synchronize_aliases(rows,[],{sha:primary},root=root)
    assert len(list((root/'artifacts/alias_history').glob('*.json')))==1


def test_doi_normalization_preserves_version_and_bundle_identity_boundaries():
    assert normalized_identifier({'doi':'10.2514/3.123','source_identifier':'DOI:10.2514/3.123'})==(
        '10.2514/3.123','DOI','DOI:10.2514/3.123')
    assert normalized_identifier({'source_identifier':'DOI:10.2514/3.123'})[0]=='10.2514/3.123'
    assert normalized_identifier({'doi':'','source_identifier':'arXiv:2007.05330v1'})[:2]==(
        'arXiv:2007.05330v1','arXiv')
    assert normalized_identifier({'doi':'','source_identifier':'DOI:10.1234/related'})[0]==''
    assert normalized_identifier({'doi':'','source_identifier':''})[0]==''
    assert normalized_identifier({'doi':'','source_identifier':'NTRS:19650013685'})[0]=='NTRS:19650013685'


def test_asset_parser_handles_parentheses_titles_uri_escaping_and_remote_links():
    text=('![plot](<images/a (1).png> "caption")\n'
          '![plot](images/a\\(2\\).png)\n'
          '[Original page 1 facsimile](images/page%20one.png#view)\n'
          '![plot](file://localhost/tmp/a.png)\n'
          '![remote](//example.org/a.png)\n'
          '![remote](file://server/a.png)\n'
          '![remote](https://example.org/a.png)\n'
          '[M](x)\n')
    assert list(local_asset_targets(text))==[
        'images/a (1).png','images/a(2).png','images/page one.png','/tmp/a.png']
    rewritten=rewrite_local_asset_targets(text,lambda path:'rebased/'+path)
    assert 'rebased/images/a (1).png> "caption"' in rewritten
    assert '[M](x)' in rewritten and 'https://example.org/a.png' in rewritten


def test_banked_derivative_uses_immutable_pages_and_rebases_images(tmp_path):
    root=tmp_path;raw=root/'artifacts';raw.mkdir();(raw/'images').mkdir()
    (raw/'images/figure.png').write_bytes(b'picture')
    page=raw/'page-0001.md';page.write_text('Original parser text.\n![F](images/figure.png)\n')
    # Improved reading view is used by the canonical corpus, never substituted
    # into a hash-bound parser batch while banking that raw JSON.
    (raw/'reading-view.md').write_text('Improved OCR picture-child text.')
    batch={'pages':[{'page':1,'path':'artifacts/page-0001.md',
                     'sha256':hashlib.sha256(page.read_bytes()).hexdigest()}]}
    bank=raw/'kg';bank.mkdir()
    text=banked_batch_markdown(batch,bank,root=root)
    assert 'Original parser text.' in text and 'Improved OCR' not in text
    assert list(local_asset_targets(text))==['../images/figure.png']
    page.write_text('Changed parser page')
    with pytest.raises(ValueError,match='Immutable parser-page'):
        banked_batch_markdown(batch,bank,root=root)


def test_text_presence_does_not_count_generated_facsimile_links_as_ocr():
    text='![Diagram label](images/p.png)\n[Original page 123 facsimile](images/page.png)\n<!-- formula-not-decoded -->'
    assert text_presence(text)['alphabetic_characters']==0
    assert text_presence(text)['state']=='LOW_TEXT_REVIEW_REQUIRED'
    blocks=page_blocks('header\n<!-- PDF page 1 -->\n'+text+'\n<!-- PDF page 2 -->\n'+'Actual OCR text. '*20)
    assert [n for n,_ in blocks]==[1,2]
    assert text_presence(blocks[1][1])['state']=='TEXT_PRESENT'


def test_readback_verifies_decoded_paths_and_rejects_outside_assets(tmp_path):
    root=tmp_path/'repo';base=root/'markdown';base.mkdir(parents=True)
    image=base/'a (1).png';image.write_bytes(b'image')
    rows=verify_assets('![A](<a%20(1).png> "caption")',base,root=root)
    assert rows==[{'path':'markdown/a (1).png','sha256':hashlib.sha256(b'image').hexdigest()}]
    with pytest.raises(FileNotFoundError,match='Missing generated asset'):
        verify_assets('![A](missing.png)',base,root=root)
    outside=tmp_path/'outside.png';outside.write_bytes(b'image')
    with pytest.raises(ValueError,match='escapes repository'):
        verify_assets('![A](../../outside.png)',base,root=root)


def test_body_probe_searches_actual_chunk_text_on_the_original_page():
    conn=sqlite3.connect(':memory:');conn.row_factory=sqlite3.Row
    conn.execute('CREATE TABLE chunks (chunk_id TEXT,doc_id TEXT,page_start INTEGER,page_end INTEGER,text TEXT)')
    conn.execute('CREATE VIRTUAL TABLE chunks_fts USING fts5(text,section,doc_id UNINDEXED,chunk_id UNINDEXED)')
    conn.execute('INSERT INTO chunks VALUES (?,?,?,?,?)',('c1','book',300,300,'Continuity and mass flux on a Rayleigh line.'))
    conn.execute('INSERT INTO chunks_fts VALUES (?,?,?,?)',('Continuity and mass flux on a Rayleigh line.','Gas Dynamics','book','c1'))
    assert body_fts_probe(conn,'book',300,'mass flux')['found']
    assert not body_fts_probe(conn,'book',299,'mass flux')['found']
    assert not body_fts_probe(conn,'book',300,'Gas Dynamics')['found']
    assert not body_fts_probe(conn,'another-document',300,'mass flux')['found']
    conn.close()
