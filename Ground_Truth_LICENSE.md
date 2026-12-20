# License of `Ground_Truth.zip`

The MIT license in [`LICENSE`](LICENSE) covers the code in this repository.
It does not cover `Ground_Truth.zip`.

`Ground_Truth.zip` holds a subset of:

Beaman, R. J. (2017). *AusBathyTopo (Great Barrier Reef) 30m 2017 - A
regional-scale depth model (20170025C)*, version of 10 November 2020, grid
Great Barrier Reef A. Geoscience Australia, Canberra.
<https://doi.org/10.4225/25/5a207b36022d2>

© Commonwealth of Australia (Geoscience Australia). Geoscience Australia
releases this dataset under the Creative Commons Attribution 4.0
International license (CC BY 4.0,
<https://creativecommons.org/licenses/by/4.0/>), as its catalog record
states (<https://pid.geoscience.gov.au/dataset/ga/115066>).

## Changes made to the source

The source download contains four grids. The three rasters in
`Ground_Truth.zip` were made from `Great_Barrier_Reef_A_2020_30m_MSL_cog.tif`:

- cut to the area 145.14–145.66° E, 14.26–14.56° S on the source's own
  0.0003° (about 30 m) WGS 84 grid, without resampling;
- every cell outside 0 to −30 m set to no data (NaN);
- divided into three separate zones for training (south-west), validation
  (north) and testing (south-east);
- left in the source's vertical datum, which approximates mean sea level
  (no conversion to EGM2008).

## Notices that come with the source

The catalog record includes these notices, quoted in full:

> GRID RESOLUTION: 0.0003° (~30 m). HORIZONTAL DATUM: WGS84. VERTICAL DATUM:
> Approximates mean sea level. DATA LIMITATIONS: AUSTRALIAN HYDROGRAPHIC
> SERVICE NOTICE: Not to be used for navigation. Certain material in this
> product are reproduced under licence by permission of The Australian
> Hydrographic Service © Commonwealth of Australia 2010-2020. All rights
> reserved. This information may not be copied, reproduced, translated, or
> reduced to any electronic medium or machine readable form, in whole or
> part, without the prior written consent of the Australian Hydrographic
> Service. GEOSCIENCE AUSTRALIA NOTICE: This gbr30 DEM incorporates data
> which are © Commonwealth of Australia (Geoscience Australia) 2010- 2020.
> The Commonwealth gives no warranty regarding the data's accuracy,
> completeness, currency or suitability for any particular purpose. This
> dataset has been compiled from a wide range of data sources of varying
> resolution and accuracy.
