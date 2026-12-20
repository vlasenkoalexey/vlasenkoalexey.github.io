# frozen_string_literal: true
#
# A small Rouge lexer for AT&T-syntax x86 assembly as compilers print it
# (```gas or ```asm). Rouge's nasm lexer is Intel syntax and marks `%reg`
# operands and `#` comments as errors.

require 'rouge'

module Rouge
  module Lexers
    class GasATT < RegexLexer
      title 'Assembly'
      desc 'AT&T-syntax x86 assembly (GNU as, LLVM output)'
      tag 'asm'
      aliases 'gas', 'att'
      filenames '*.s', '*.S'

      state :root do
        rule %r/[ \t]+/, Text
        rule %r/\n/, Text
        rule %r/#.*$/, Comment::Single
        rule %r(//.*$), Comment::Single
        rule %r/"(\\.|[^"\\])*"/, Str::Double
        rule %r/^[ \t]*[.\w$@]+:/, Name::Label
        rule %r/\.[A-Za-z_][\w.]*/, Keyword::Pseudo
        rule %r/%[a-z][a-z0-9]*(\(\d\))?/, Name::Variable
        rule %r/\$?-?0x[0-9a-fA-F]+/, Literal::Number::Hex
        rule %r/\$?-?\d+/, Literal::Number::Integer
        rule %r/^[ \t]*[a-z][a-z0-9.]*\b/, Keyword
        rule %r/(?<=:)[ \t]*[a-z][a-z0-9.]*\b/, Keyword
        rule %r/[A-Za-z_.$@][\w.$@]*/, Name
        rule %r/[(),:+*\-\[\]{}<>=]/, Punctuation
        rule %r/./, Text
      end
    end
  end
end
