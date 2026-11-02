# Input format of the validation pipeline

The response data of the paper are held by the survey operator under confidentiality agreements and are not
part of this repository. To run the pipeline on comparable data, place the following in `$CAT_WORKDIR`
(default `./work`). Nothing in `$CAT_WORKDIR` should ever be committed (see `.gitignore`).

## raw_data/

One Excel file per administration ("firm-year"), named `<fid>_<organization>_raw_<year>.xlsx`, where `fid` is a
three-digit file number. The organization name is used only to assign anonymous codes (C01, C02, ...), which are
written to `private/company_codes.json`; outputs carry the codes, never the names.

* First sheet: one row per respondent, one column per item; Likert responses coded 1-5.
* Item columns are either named `<number>. <item text>` or coded `Q<number>`. Coded files must contain a further
  sheet with the code in its first column and the item text in its third column. Codes are not comparable
  between files; items are always matched across files by their normalized text (`common.item_texts`).

## domain_map.json

`{ "<file name>": { "<column name>": "<domain>" } }` with the five domains of the instrument
(`태도와행동`, `리더십`, `조직문화`, `윤리`, `인사제도`; English codes AB, LD, OC, ET, HR). Columns in survey order.
It can be produced from a master item list with `validation/mapping.py build`.

## private/master_items.csv

Columns `domain,text`: the five-point Likert items of the current master questionnaire. Used only by
`mapping.py`.
