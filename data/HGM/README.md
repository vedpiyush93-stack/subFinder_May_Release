# dbCAN-HGM clusters without a substrate

CAZyme gene clusters (CGCs) from dbCAN-HGM, the human-gut CGC database
([pro.unl.edu/dbCAN_HGM](https://pro.unl.edu/dbCAN_HGM); Yan et al., *Nucleic Acids Res.* 54(D1):D555–D563, 2026,
[doi:10.1093/nar/gkaf1185](https://doi.org/10.1093/nar/gkaf1185)). dbCAN-HGM lists 121,883 CGCs from 6,031
human-gut genomes, and 4,640 of them have a substrate. These files hold the ones that do not, exported from
dbCAN-HGM in December 2026 for subFinder to predict.

| File | CGCs | |
|---|---:|---|
| `application_117185CGCs_unlabeled.tsv` | 117,185 | every CGC without a substrate |
| `application_85220CGCs_unlabeled_noGTonly.tsv` | 85,220 | the same, without GT-only CGCs |

A GT-only CGC has glycosyltransferases (sometimes a CBM) but no GH, PL, CE or AA. The second file is an exact
subset of the first, with the same gene lists. The 31,965 CGCs it leaves out are 31,844 GT-only CGCs and
121 with GTs and a CBM.

Columns, tab-separated:

| Column | |
|---|---|
| `cgc_name` | the CGC's identifier in dbCAN-HGM, `<genome>_CGC<n>` |
| `cgc_family` | its dbCAN-HGM CGC family, or empty when it is in none |
| `seq` | its genes in order, comma-separated; `|` joins the domains of one gene; `null` is a gene with no CAZy, transporter, regulator or sensor annotation |

The predictions for these clusters, and the code that makes them, are in
[`scripts/dec2026/application/`](../../scripts/dec2026/application/).
