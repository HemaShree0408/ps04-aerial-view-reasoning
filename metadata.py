# pip install Pillow
from PIL import Image, ExifTags

def get_metadata_pillow(image_path):
    metadata = {}
    with Image.open(image_path) as img:
        # 1. Basic image attributes
        metadata["Basic"] = {
            "Filename": img.filename,
            "Format": img.format,
            "Mode": img.mode,
            "Size (WxH)": img.size,
            "Info Dict": img.info,  # Contains PNG chunks, DPI, ICC profile, etc.
        }

        # 2. Extract EXIF data
        exif_data = img.getexif()
        if exif_data:
            exif_dict = {}
            for tag_id, value in exif_data.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                exif_dict[tag] = str(value)

            # 3. Extract GPS IFD (if available)
            try:
                gps_ifd = exif_data.get_ifd(ExifTags.IFD.GPSInfo)
                if gps_ifd:
                    gps_dict = {}
                    for gps_tag_id, gps_val in gps_ifd.items():
                        gps_tag = ExifTags.GPSTAGS.get(gps_tag_id, gps_tag_id)
                        gps_dict[gps_tag] = str(gps_val)
                    exif_dict["GPSInfo"] = gps_dict
            except Exception:
                pass

            metadata["EXIF"] = exif_dict

    return metadata

if __name__ == "__main__":
    import pprint
    data = get_metadata_pillow(r"E:\Hackathon\CIT_Hackathon_PS04_aerial\train\images\t0a0830f3_post.jpg")
    pprint.pprint(data)