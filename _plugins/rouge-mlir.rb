# frozen_string_literal: true
#
# A small Rouge lexer for MLIR text (```mlir). Rouge has none, and the LLVM lexer
# marks MLIR's dialect-prefixed ops and tensor types as errors.

require 'rouge'

module Rouge
  module Lexers
    class MLIR < RegexLexer
      title 'MLIR'
      desc 'MLIR textual IR (dialect ops, SSA values, shaped types)'
      tag 'mlir'
      filenames '*.mlir'

      state :root do
        rule %r/\s+/, Text
        rule %r(//.*$), Comment::Single
        rule %r/"(\\.|[^"\\])*"/, Str::Double
        # SSA values, block labels, symbols, attribute and type aliases
        rule %r/%[\w.$-]+(#\d+)?/, Name::Variable
        rule %r/\^[\w.$-]+/, Name::Label
        rule %r/@[\w.$-]+/, Name::Function
        rule %r/#[\w.$-]+/, Name::Attribute
        rule %r/![\w.$-]+/, Keyword::Type
        # shaped and builtin types
        rule %r/\b(tensor|memref|vector|complex|tuple)\b(?=<)/, Keyword::Type
        rule %r/\b(\d+|\?)(x(\d+|\?))*x(?=[a-z])/, Literal::Number
        rule %r/\b(i\d+|si\d+|ui\d+|f16|bf16|f32|f64|f80|f128|index|none)\b/,
             Keyword::Type
        rule %r/\b(affine_map|affine_set|dense|sparse|array|unit)\b/,
             Name::Builtin
        # dialect.op names: stablehlo.add, linalg.generic, scf.for, func.func
        rule %r/\b[a-z_][\w]*(\.[a-z_][\w]*)+\b/, Keyword
        rule %r/\b(func|module|return|to|step|ins|outs|iter_args|private|
                  public|true|false|attributes|loc)\b/x, Keyword::Reserved
        rule %r/-?\b\d+\.\d*([eE][-+]?\d+)?\b/, Literal::Number::Float
        rule %r/-?\b0x[0-9a-fA-F]+\b/, Literal::Number::Hex
        rule %r/-?\b\d+\b/, Literal::Number::Integer
        rule %r/->/, Operator
        rule %r/[=:*+?]/, Operator
        rule %r/[()\[\]{}<>,.]/, Punctuation
        rule %r/[A-Za-z_][\w$]*/, Name
        rule %r/./, Text
      end
    end
  end
end
