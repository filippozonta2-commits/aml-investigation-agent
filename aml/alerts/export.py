def safe(value):
    if isinstance(value,str) and (value.startswith(("\t","\r","\n")) or
                                  value.lstrip().startswith(("=","+","-","@"))):
        return "'"+value
    return value
