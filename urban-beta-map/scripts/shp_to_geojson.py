import geopandas as gpd
import os

# ✅ 改成你自己的 shp 路径（注意 shp 的 .dbf/.shx/.prj 要在同目录）
SHP_IN = r"D:\Projects\urban-beta-map\data\world map.shp"

# 输出到项目 data 文件夹
HERE = os.path.dirname(os.path.abspath(__file__))  # scripts/ 目录
GJSON_OUT = os.path.normpath(os.path.join(HERE, "..", "data", "countries.geojson"))

# ✅ 确保 data 目录存在
os.makedirs(os.path.dirname(GJSON_OUT), exist_ok=True)

gdf = gpd.read_file(SHP_IN)

if "ISO_A3" not in gdf.columns:
    raise ValueError("Shapefile 缺少 ISO_A3 字段")

gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.05, preserve_topology=True)
gdf.to_file(GJSON_OUT, driver="GeoJSON")
print("Saved:", GJSON_OUT)
