{% if src %}
set(TVM_FFI_{{name}}_SRC
  {{ src|join(' ') }}
)

{% if includes %}
# TODO: check if CLion support this:
# https://youtrack.jetbrains.com/issue/CPP-16510/CLion-does-not-handle-per-file-include-directories
set_source_files_properties(
  {{'${TVM_FFI_' + name + '_SRC}'}}
  PROPERTIES INCLUDE_DIRECTORIES "{{ includes }}")
{% endif %}

{% if cxx_flags %}
set_property(
  SOURCE {{'${TVM_FFI_' + name + '_SRC}'}}
  APPEND PROPERTY
  COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:{{ cxx_flags }}>")
{% endif %}

# Give the unique ops name to the tvm-ffi binding sources only, so that the
# other compilation units do not depend on it.
set_property(
  SOURCE {{'${TVM_FFI_' + name + '_SRC}'}}
  APPEND PROPERTY
  COMPILE_DEFINITIONS "TVM_FFI_EXTENSION_NAME=${OPS_NAME}")

list(APPEND SRC {{'"${TVM_FFI_' + name + '_SRC}"'}})
{% endif %}
